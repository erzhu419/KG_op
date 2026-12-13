# GP-FTA anonymous review supplement

This archive accompanies *Certification-Aligned Search for Chance-Constrained Simulation Optimization*. The offline workflow checks the supplied run and slot ledgers, fitted inputs and compact records, reconstructs the comparisons specified below, and regenerates 29 tables and three figures. Some summaries are inputs to these checks. The package omits the raw historical trajectories and individual step traces. See `U3_REPLAY.md` for separate historical materials. Section 4 describes the publisher files required for typesetting and the separate Lean build.

## Reading the frozen records

The following interpretations and the accompanying article take precedence over historical study notes and introductory comments in the preserved scripts. All study paths below are relative to `SC-OLH-KG/paper_artifacts`.

- `codesigned_single_slot_equal_budget/README.md` and the introductions of `scripts/run_equal_budget_single_slot_replay.py` and `scripts/run_codesigned_single_slot_equal_budget.py` use stronger language about matching and optimality. The co-designed rule optimizes a working score with no Bayes optimality guarantee. A 389-call single slot approximates the original full-block average of 389.116 calls. Individual totals are 248, 376 or 516. The 253-draw pricing calculation uses the frozen original primary in `equal_budget_single_slot_replay/paired_equal_budget_rows.csv`. The re-nominated and co-designed controls answer different questions.
- `scripts/run_model_b_matched_pool.py` and `scripts/run_model_b_native_facsize.py` overstate isolation of the likelihood. The binary implementation changes objective modeling, scoring and nomination. The generator is shared but adaptive pools may differ. For 734.31 and 734.86 use `v2_or_model_b_matched_pool`. The 737.92 and 836.10 in `v2_or_model_b_native_facsize/README.md` belong to the earlier study.
- The two terminal variants freeze the search history. Menu expansion changes the empirical incumbent calculation. Screened maximization uses a blended reference, both guard flags and at most 14 policies. In the historical Archive KG and Archive TS suites the empirical comparison guard operates when active.
- The vectorized gate receipts agree with all 172 original decisions. The prefix counts are computed on those same blocks and inherit their decisions. A separate serial full loop and serial early stop also match on all 172. The two full implementations disagree on 44 selected outcomes including eight changes in certification. Compare costs and decisions within each pair. The default in `terminal_disagreement.json` uses the serial record. Companion Table EC.7A reports variant costs relative to the original reference.
- The weak-coefficient control uses an archive-derived basis. The two-replication prediction experiment reuses the task-index seed across domains. Predictions condition on the initial design. Unbiasedness applies to paired differences in squared pass-power errors. Holm adjustments apply within the families described in the companion.

## Certification-aligned search revision

The current manuscript uses short names. Cascade KG, CA-TS, marginal KG and single-slot KG correspond to the preserved ledger identifiers GP-FTA-ECKG, PublicPsi-TargetGP-TS, GP-FTA-FeasibleKG and GP-FTA-SingleSlotKG. The closure and cost studies use matched tasks and two streams per task. The native external check has one SimOpt problem and eight paired streams. Historical cohort identifiers and original unfavorable runs remain available.

The main table builder also regenerates the paired representation decomposition, tariff comparison, and equal-budget single-slot verification table. To reconstruct the task-level inputs and intervals, run the following from the extracted root:

~~~sh
python SC-OLH-KG/manuscript_v2_or/build_decision_comparisons.py --json decision_comparisons_check.json
diff decision_comparisons_check.json SC-OLH-KG/paper_artifacts/v2_or_certification_referee_v1/decision_comparisons.json
study=SC-OLH-KG/paper_artifacts
fact="$study/v2_or_claude14_factorial_v1"
delta="$study/full_delta_terminal_replay"
eqbud="$study/equal_budget_single_slot_replay"
codesig="$study/codesigned_single_slot_equal_budget"
tight="$study/tightened_marginal_kg_baseline"
checks=$(mktemp -d)
python SC-OLH-KG/manuscript_v2_or/build_decision_comparisons.py --terminal-disagreement "$checks/disagreement.json"
cmp "$checks/disagreement.json" "$study/v2_or_certification_referee_v1/terminal_disagreement.json"
python scripts/analyze_round14_factorial.py --ledger "$fact/per_run_ledger.csv" --output "$checks/factorial.json"
python scripts/verify_round14_factorial_readout.py "$fact/factorial_readout.json" "$checks/factorial.json"
python scripts/run_full_delta_terminal_replay.py summarize --csv "$delta/paired_terminal_rows.csv" --out "$checks/terminal.json"
cmp "$checks/terminal.json" "$delta/summary.json"
python scripts/run_equal_budget_single_slot_replay.py summarize --csv "$eqbud/paired_equal_budget_rows.csv" --out "$checks/equal_budget.json"
cmp "$checks/equal_budget.json" "$eqbud/summary.json"
python scripts/run_codesigned_single_slot_equal_budget.py selftest
python scripts/run_codesigned_single_slot_equal_budget.py summarize --csv "$codesig/paired_codesigned_rows.csv" --out "$checks/codesigned.json"
cmp "$checks/codesigned.json" "$codesig/summary.json"
python scripts/run_tightened_marginal_kg.py selftest
python scripts/run_tightened_marginal_kg.py summarize --csv "$tight/paired_tightened_marginal_rows.csv" --out "$checks/tightened.json"
cmp "$checks/tightened.json" "$tight/summary.json"
python scripts/verify_round14_native_compact.py "$study/v2_or_round14_native"
python scripts/run_model_b_native_facsize.py selftest
python scripts/run_model_b_matched_pool.py selftest
python scripts/run_model_b_matched_pool.py summarize --compact "$study/v2_or_model_b_matched_pool/model_b_compact.json" --out "$checks/model_b_matched.json"
cmp "$checks/model_b_matched.json" "$study/v2_or_model_b_matched_pool/model_b_compact.json"
python scripts/audit_model_b_quadrature_sensitivity.py selftest
python scripts/audit_model_b_quadrature_sensitivity.py summarize --readout "$study/v2_or_model_b_matched_pool/quadrature_sensitivity_readout.json" --out "$checks/model_b_quad.json"
cmp "$checks/model_b_quad.json" "$study/v2_or_model_b_matched_pool/quadrature_sensitivity_readout.json"
python scripts/run_model_b_native_facsize.py summarize --compact "$study/v2_or_model_b_native_facsize/model_b_compact.json" --out "$checks/model_b.json"
cmp "$checks/model_b.json" "$study/v2_or_model_b_native_facsize/model_b_compact.json"
boundary="$study/v2_or_boundary_one_query_v1"
python scripts/run_round14_boundary_one_query.py --protocol "$boundary/protocol.json" --output "$checks/boundary.json"
cmp "$checks/boundary.json" "$boundary/readout.json"
python verify_plan_b_readouts.py --output-dir "$checks/plan_b"
python verify_archive_contrasts.py --output "$checks/archive.json"
python verify_decision_receipts.py
python verify_controlled_truth_resolved.py --output "$checks/controlled_truth.json"
python -m pytest -q test_plan_b_replay.py test_archive_contrasts.py test_controlled_truth_resolved.py
~~~

### Scope of the offline checks

Run Section 1 first to verify the release manifest and install the pinned dependencies. To check just the new contrasts, run the final five commands above from the extracted root with a fresh `checks=$(mktemp -d)`. No simulator, remote inputs or original machine paths are needed.

* The first command regenerates the fair single-slot summary using the historical formatter and draw accounting, with separate checks on the paired statistics. It rebuilds the facility readout and 300 rows of 21 numeric fields from frozen aggregate curves. Run-level summaries supply additional checks. Five values in the facility summary can differ by about 1e-12 due to rounding of the compact inputs. The comparison uses absolute tolerance 2e-12 and relative tolerance 2e-10. The curves do not contain the 48 individual paths.
* The second command checks the task identities and seeds in two studies, combines the two streams per task and reports paired intervals, Holm adjustments, domain omissions and certification outcomes. Positive cost differences favor the right-hand method. The four transfer comparisons form an exploratory family separate from the planned search contrasts.
* The third command joins the compact vectorized gate outcomes to the original ledger by domain, task and stream. It checks the serial match flags, four call totals, differences across implementations and dual-pass cost comparisons in the historical suites. It does not regenerate random paths.
* The fourth command checks the supplemental file hashes, paired-$t$ intervals and $p$-values from the sealed summaries, Holm adjustments, structural pooled summaries, facility decompositions, binomial audit intervals, eight reconciled audits and call totals. The bundled supplemental files store sealed aggregate contrast and reconciliation readouts rather than raw per-stream task vectors; as with other internal protocols in this archive, the supplemental protocol and bounded amendment are author-authored internal specifications rather than independently third-party timestamped registries. The tests include corrupted inputs.
* The release manifest distinguishes the execution snapshot (`fe8df909…`) from the anonymized Python tree (`36feb2e8…`). Deployment helpers were omitted and machine identifiers removed. The internal execution runners retain their original code checks. In particular, their Plan B `summarize` and `describe` entry points require the execution tree. Use the offline commands above in this archive. Never replace an execution digest to make a runner accept a different tree.

The terminal replays fix the existing primary and compare full-$\delta$ single-slot verification at 15 prefix lengths ($K=59,93,124,153,181,208,234,253,260,286,311,336,361,380,386$) (including $K=93$, approximately mean-matched $K=253$ at $389$ vs.\ $389.1$ calls, and worst-case cap $K=380$) to the executed three-slot cascade; `codesigned_single_slot_equal_budget` adds closed-loop single-slot KG co-designed from step $n=0$ for $(K,\delta=0.05)$ at $K \in \{253, 260\}$, `v2_or_plan_b_fair_single_slot_v1` adds fair frozen single-slot re-nominations ($a_0\ge 0.55$, no backup discounting) and safeguarded closed-loop co-designed single-slot KG at $K \in \{253, 260\}$, and `v2_or_plan_b_facsize_diagnostics_v1` adds five-arm `FACSIZE-Ext` acquisition attribution, warm-versus-cold backbone comparisons, and step-level search-stall telemetry (paired against the bundled `v2_or_rev10_or_complete_v1` compact inputs). The native experiment uses the upstream FACSIZE-1 model. See the included study directories `full_delta_terminal_replay`, `equal_budget_single_slot_replay`, `codesigned_single_slot_equal_budget`, `tightened_marginal_kg_baseline`, `v2_or_plan_b_fair_single_slot_v1`, `v2_or_plan_b_facsize_diagnostics_v1`, `v2_or_round14_native`, `v2_or_model_b_matched_pool`, `v2_or_model_b_native_facsize`, and `v2_or_claude14_factorial_v1` under `SC-OLH-KG/paper_artifacts` for their frozen designs, split-specific calls, and compact readouts.

## Included studies

- The sealed implementation under `SC-OLH-KG/v2_or` (`fe8df9098424...`) ran 1,376 distinct core optimization runs: 720 five-arm runs on the 72-task discrete-event simulation panel (`v2_or_eckg_sure_confirm_v1`) plus 432 additional cold-configuration runs and 224 14-market OPSD battery-storage runs (`v2_or_metaprior_opsd_confirm_v1`, specified in internal protocol `PREREGISTRATION_METAPRIOR_OPSD_20261120.json`; note that all `PREREGISTRATION_*.json` and `PROTOCOL_*.json` files in this archive are internal project specifications with self-reported timestamps—earlier cohorts tracked in Git and later revision supplements `REV10`/`REV12`/`REV13` authored in the working tree—not registrations on an external public registry and not independently third-party timestamped). Search, verification, and held-out audit blocks alternate within the historical period.
- Adapted external baselines, exact network/stream-paired cross-dimension `FACSIZE-Ext` (adapted from `SimOpt` `FACSIZE-1`), parsimonious `GP-FTA-Lite`, Stage-A contender caps, budget-aligned drift-hardened grid gates, same-curtailed-contract cost accounting, and dual-protocol bridge (`v2_or_rev10_or_complete_v1`, `v2_or_rev12_exact_audit_v1`, and `v2_or_rev13_exact_pairing_v1`, specified in `PROTOCOL_REV10_OR_COMPLETE_20261122.json`, `PROTOCOL_REV12_EXACT_AUDIT_20261122.json`, and `PROTOCOL_REV13_EXACT_PAIRING_20261122.json`): `v2_or_rev12_exact_audit_v1` and `v2_or_rev13_exact_pairing_v1` provide (i) exact fantasy-difference Ungredda & Branke (2024) Constrained KG adaptations in raw space (`UB24-Adap-RawGP-cKG-3Slot`) and shared `psi` (`UB24-Adap-PsiGP-cKG-3Slot`) over all 160 candidates without truncation (unit-tested in `test_external_baselines_exact.py` so single-candidate VOI == 0 identically), (ii) fixed-archive target-only multi-source discrepancy GP (`misoGP-GateKG-3Slot`, adapting Poloczek, Wang & Frazier 2017 to sunk cross-dimension archives), (iii) exact within-leave-one-out Feurer, Letham & Bakshy (2018) `RGPE-Adap2018-3Slot` and `RGPE-Adap2018-on-Psi`, (iv) pure single-factor `GP-FTA-SingleSlotKG-CommonScreen`, production-pool vs. diagnostic-pool `F_0` median candidate gate power (`f0_prod_p0_med` and `f0_p0_med`), and matched-worker non-simulation surrogate timing paired with prefix-recomputed curtailed call counts across `GP-FTA-ECKG`, `GP-FTA-SingleSlotKG`, and `GP-FTA-Lite`, (v) 24 author-constructed cross-dimension `FACSIZE-Ext` target networks (`d_s in {6,9} -> d_t in {18,24}`, target seeds `950000 + 521 * t_idx` strictly disjoint from source seeds `910000 + 521 * s_idx`, `x_sq = 0.88`, verified 48/48 fingerprint-and-stream paired across all eight arms in `v2_or_rev13_exact_pairing_v1`), and (vi) OPSD Grid drift-hardened clean-up (`alpha_ver = 0.03`, `(122,139,152)`) comparing pure verification tightening (`alpha_nom = 0.05` on `(112,128,140)`) against budget-aligned joint nomination+verification tightening (`alpha_nom = 0.03` AND `slot_budgets = (122,139,152)` in both nomination and verification, verified in `v2_or_rev13_exact_pairing_v1` so `k_crit = (0,0,0)` and gate power > 0) with exact `selected_slot` (`0/1/2`) and market tracking.
- Implemented search comparators, counterfactual, curtailment, calibration, and `TandemQueueNv` generic-summary studies (`v2_or_rev7_or_panel_v1` and `v2_or_rev8_definitive_v1`, specified in internal protocols `PREREGISTRATION_REV7_OR_PANEL_20261121.json` and `PREREGISTRATION_REV8_DEFINITIVE_AUDIT_20261121.json`): (i) 1,204 four-domain closed-loop runs across `SCBO-3Slot`, `RGPE-on-Psi-3Slot`, `PooledSourceResGP-KG-3Slot` (stored under key `WarmStart-MTGP-KG-3Slot` in the `rev7` ledger), `GP-FTA-LatentNEI-3Slot`, `Unvisited+Slot0KG` (`GP-FTA-AllowUnvisited`), `RestrictedMaxU` (`GP-FTA-DirectMaxU`), and `GP-FTA-LongSearch-k0`, (ii) 172 frozen-search terminal comparisons (`TermOnly-AllowUnvisited` and screened `TermOnly-UnthreshMaxU` with at most 14 candidates) and coupled draw-by-draw serial curtailment timings (`Streaming-Curtailed-k1` vs. `FixedLoop-k1`) in `v2_or_rev8_definitive_v1`, alongside 172 four-level exact binomial gate-stringency evaluations (`k* in {0, 1, 2, 3}`), (iii) 86 fixed 400-candidate offline audited reference benchmarks (`Ref-400`), (iv) 240 closed-loop runs on the author-constructed 24-task four-channel tandem queueing-newsvendor synthetic benchmark (`SimOpt_TandemCntNv`) using strictly simulator-free policy-profile summaries `psi_generic(x)`, (v) 24-state 24-scramble `LatentNEI` and HVD-buffer sensitivity diagnostics, and (vi) 72-task unseen-DES squared-error scores against the unbiased hypergeometric U-statistic `C_hat_U` (providing exact unbiased paired gate-power MSE differences), 400-draw audit-plug-in gate RMSE, audit-estimated positive-part Slot-0 improvement, representation-shared model controls (`EB-LinearDict-on-Psi`, `PooledSourceResGP-on-Psi`, independent-marginal 64-bootstrap `RGPE-BootstrapRank-on-Psi`, and `Fixed50-Ensemble-on-Psi`), four implementation-component ablations, forecast-fed HVD-controlled generic-`psi` (`Psi-GenericPhysOnly` and `Psi-GenericForecastFull`), public-forecast corruption (`ForecastNoise-15%`), shift-scale sensitivity (`{1.0, 1.3, 1.6}`), and exact-`omega_M = p/(M_src + p)` scaling across `M_src in {3, 4, 6, 12}` (protocol sequence, baseline fidelity distinctions, and family definitions appear in the electronic companion).
- Earlier diagnostic receipts cover (i) static prediction after eight observations on 86 tasks (`propagation_audit`), (ii) direct single-probe cross-policy propagation on both the 86-task panel (`direct_propagation_exploratory_86`) and 72 newly generated unseen DES tasks (`direct_propagation_confirm_fresh_72`, specified in internal protocol `PREREGISTRATION_REV5_PROPAGATION_CONFIRM_20261121.json`), (iii) a separate 96-state query study, and (iv) the 24-state re-evaluated full-bank reference winner and sampled-incumbent `PlugIn-cEI` comparison across 24 independent `256 x 1,024` Sobol scrambles (`eckg_multiscramble_cei`, stored under key `UB-cEI` in the JSON receipt) alongside `eckg_reference_states.json`. All seven compact fitted source priors (`SC-OLH-KG/paper_artifacts/v2_or_u3_confirm_v1/source_bundles/*/prior_default.pkl`, `SC-OLH-KG/paper_artifacts/v2_or_rev7_or_panel_v1/simopt_prior_default.pkl`, and `SC-OLH-KG/paper_artifacts/v2_or_rev10_or_complete_v1/facsize_prior_default.pkl`) are bundled directly in this supplement.
- `maintenance/SC-OLH-KG/v2_or/simulators/opsd_storage.py` contains the post-campaign split-routing update so verification-pool rechecks route through `simulate_replications(split="verification")`. The sealed execution snapshot under `SC-OLH-KG/v2_or` preserves the scientific code that produced the frozen ledgers (`experiment_execution_sha256 = fe8df9098424...` recorded from the full internal export; this anonymous review supplement omits the two site-specific cluster launcher scripts `run_v2_lean_cluster.py` and `sync_v2_cluster.py` and anonymizes cluster node hostnames in three active runner scripts `campaign_runner.py`, `run_eckg_prefix_audit.py`, and `run_p1_diagnostics.py`—listed in `REPLICATION_MANIFEST.json` under `report_and_deployment_metadata_adapted_for_review`—yielding the packaged review hash `review_supplement_python_sha256.prospective_active = 36feb2e8...` verified by `verify_review_supplement.py`), where `opsd_storage.py` metered the 201 verification-law 8,000-draw post-deployment rechecks (1,608,000 draws) under `audit_calls` rather than `verification_calls` (documented explicitly in `v2_or_metaprior_opsd_confirm_v1/metaprior_opsd_panel_readout.json`; compare `as_reported/metaprior_opsd_panel_readout.json` for the original counter breakdown).
- Frozen execution snapshots `frozen_referee/SC-OLH-KG` (384-run matched coefficient-prior and terminal-replay study `v2_or_gpfta_referee_ablation_v1`), `frozen_independent/SC-OLH-KG` (432-run single-slot quadrature panel `v2_or_kg_quadrature_confirm_v1`), and `frozen_u3/SC-OLH-KG` (9,796-run four-domain benchmark across `v2_or_u3_confirm_v1`, `v2_or_u3_messy_archive_v1`, and `v2_or_u3_live_sumo_v1`).
- Mechanized Lean 4.31.0 modules under `proof/SCOLHKG/V2OR/` (`DebiasedSubspace.lean`, `TemperedHVD.lean`, `FunctionalTransferRisk.lean`, `VerificationKGAmortization.lean`, `SequentialTheory.lean`) and `proof/SCOLHKG/V2ORProofInterface.lean` verifying all 24 audited declarations (algebraic identities, finite-sum inequalities, sample-path implications, and conditional ranking bounds) with zero `sorry`.
- Third-party provenance and restoration recipes in `LICENSES.md` and `restore_review_inputs.py`, plus raw-archive audit documentation in `U3_REPLAY.md`.

## 1. Verify archive contents and regenerate all 29 generated tables and 3 figures

Run from the extracted supplement root on Linux x86_64 with CPython 3.10. Every generated manuscript and Electronic Companion table (`29` `.tex` tables in `tables/`) and vector figure (`3` `.pdf` figures in `figures/`) regenerates deterministically from the sealed CSV ledgers and compact JSON readouts with zero simulation calls:

```bash
python3 verify_review_supplement.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

report=$(mktemp -d)
python SC-OLH-KG/manuscript_v2_or/build_u4_tables_and_figures.py --output-dir "$report"
diff -qr SC-OLH-KG/manuscript_v2_or/tables "$report/tables"
diff -qr SC-OLH-KG/manuscript_v2_or/figures "$report/figures"
```

## 2. Rebuild prospective, frontier, counterfactual, calibration, and query-diagnostic readouts

Use a temporary output directory to recompute the published readouts from the included ledgers and compact diagnostic receipts. These commands make zero simulation calls.

```bash
readout=$(mktemp -d)

# 720-run five-arm ablation readout
prosp=SC-OLH-KG/paper_artifacts/v2_or_eckg_sure_confirm_v1
python summarize_prospective_panel.py --campaign-dir "$prosp" --output "$readout/prospective_panel_readout.json"
cmp "$prosp/prospective_panel_readout.json" "$readout/prospective_panel_readout.json"

# 656-run cold-configuration and 336-dimensional grid study
mp_opsd=SC-OLH-KG/paper_artifacts/v2_or_metaprior_opsd_confirm_v1
python summarize_metaprior_opsd_panel.py --campaign-dir "$mp_opsd" --prospective-dir "$prosp" \
  --output "$readout/metaprior_opsd_panel_readout.json"
cmp "$mp_opsd/metaprior_opsd_panel_readout.json" "$readout/metaprior_opsd_panel_readout.json"

# Search comparators, Ref-400 ratios, closed-loop contract variants, and gate curtailment
rev7=SC-OLH-KG/paper_artifacts/v2_or_rev7_or_panel_v1
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_rev7_closedloop_study.py summarize \
  --out-dir "$rev7" --ledger-csv "$rev7/per_run_ledger.csv" \
  --summary-path "$readout/rev7_closedloop_readout.json"
cmp "$rev7/rev7_closedloop_readout.json" "$readout/rev7_closedloop_readout.json"

# Author-constructed tandem queueing-newsvendor generic-psi benchmark, shift sensitivity, and 24-state LatentNEI
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_rev7_prior_and_simopt_study.py summarize \
  --out-dir "$rev7" --summary-path "$readout/rev7_prior_and_simopt_readout.json"
cmp "$rev7/rev7_prior_and_simopt_readout.json" "$readout/rev7_prior_and_simopt_readout.json"

# Frozen-search terminal variants, serial streaming curtailment, unbiased paired gate MSE differences, 64-bootstrap RGPE, and exact-omega_M scaling
rev8=SC-OLH-KG/paper_artifacts/v2_or_rev8_definitive_v1
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_rev8_definitive_supplement.py summarize \
  --out-dir "$rev8" --summary-path "$readout/rev8_definitive_readout.json"
cmp "$rev8/rev8_definitive_readout.json" "$readout/rev8_definitive_readout.json"

# Adapted external baselines, FACSIZE-Ext, GP-FTA-Lite, Stage-A caps, OPSD drift gate, and dual-protocol bridge
rev10=SC-OLH-KG/paper_artifacts/v2_or_rev10_or_complete_v1
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_rev10_or_complete_study.py summarize \
  --out-dir "$rev10" --summary-path "$readout/rev10_complete_readout.json"
cmp "$rev10/rev10_complete_readout.json" "$readout/rev10_complete_readout.json"

rev12=SC-OLH-KG/paper_artifacts/v2_or_rev12_exact_audit_v1
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_rev12_exact_audit_study.py summarize \
  --out-dir "$rev12" --rev10-dir "$rev10" \
  --ledger-csv "$readout/rev12_per_run_ledger.csv" \
  --summary-path "$readout/rev12_exact_audit_readout.json"
cmp "$rev12/rev12_exact_audit_readout.json" "$readout/rev12_exact_audit_readout.json"
cmp "$rev12/per_run_ledger.csv" "$readout/rev12_per_run_ledger.csv"

rev13=SC-OLH-KG/paper_artifacts/v2_or_rev13_exact_pairing_v1
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_rev13_exact_pairing_study.py summarize \
  --out-dir "$rev13" --rev10-dir "$rev10" --rev12-dir "$rev12" \
  --ledger-csv "$readout/rev13_per_run_ledger.csv" \
  --summary-path "$readout/rev13_exact_pairing_readout.json"
cmp "$rev13/rev13_exact_pairing_readout.json" "$readout/rev13_exact_pairing_readout.json"
cmp "$rev13/per_run_ledger.csv" "$readout/rev13_per_run_ledger.csv"
PYTHONPATH=SC-OLH-KG:scripts python -m pytest -q test_external_baselines_exact.py

# Verify the maintenance fix for per-pool metering on a disposable copy of the simulator
meter_test=$(mktemp -d)
cp -a SC-OLH-KG/v2_or "$meter_test/v2_or"
cp maintenance/SC-OLH-KG/v2_or/simulators/opsd_storage.py "$meter_test/v2_or/simulators/"
PYTHONPATH="$meter_test:SC-OLH-KG" python -m pytest -q maintenance/SC-OLH-KG/tests/test_opsd_audit_accounting.py

# Per-task contributions to the 86-task propagation and representation audit
python scripts/run_metaprior_propagation_audit.py summarize \
  --out-dir "$mp_opsd/propagation_audit" --summary-path "$readout/metaprior_propagation_readout.json"
cmp "$mp_opsd/metaprior_propagation_readout.json" "$readout/metaprior_propagation_readout.json"
python summarize_inventory_covariance.py "$mp_opsd/propagation_audit" \
  --output "$readout/inventory_covariance_readout.json"
cmp "$mp_opsd/inventory_covariance_readout.json" "$readout/inventory_covariance_readout.json"

# Historical single-nomination reference (12 task receipts, two search states each)
python scripts/run_eckg_reference_validation.py summarize \
  --out-dir "$prosp/eckg_ref_val" --summary-path "$readout/eckg_reference_validation_readout.json"
cmp "$prosp/eckg_reference_validation_readout.json" "$readout/eckg_reference_validation_readout.json"

# Corrected 24-state comparison and 24-scramble PlugIn-cEI audit
python scripts/summarize_eckg_reference_correction.py summarize \
  --states "$prosp/eckg_reference_states.json" --output "$readout/eckg_reference_validation_corrected.json"
cmp "$prosp/eckg_reference_validation_corrected.json" "$readout/eckg_reference_validation_corrected.json"

PYTHONPATH=SC-OLH-KG:scripts python scripts/run_eckg_multiscramble_cei_audit.py summarize \
  --out-dir "$prosp/eckg_multiscramble_cei" --states-path "$prosp/eckg_reference_states.json" \
  --summary-path "$readout/eckg_multiscramble_cei_readout.json"
cmp "$prosp/eckg_multiscramble_cei_readout.json" "$readout/eckg_multiscramble_cei_readout.json"

# Direct single-probe cross-policy propagation
PYTHONPATH=SC-OLH-KG:scripts python scripts/run_direct_propagation_study.py summarize \
  --panel exploratory_86 --out-dir "$mp_opsd/direct_propagation_exploratory_86" \
  --summary-path "$readout/direct_propagation_exploratory_86_readout.json"
cmp "$mp_opsd/direct_propagation_exploratory_86_readout.json" "$readout/direct_propagation_exploratory_86_readout.json"

PYTHONPATH=SC-OLH-KG:scripts python scripts/run_direct_propagation_study.py summarize \
  --panel confirm_fresh_72 --out-dir "$mp_opsd/direct_propagation_confirm_fresh_72" \
  --summary-path "$readout/direct_propagation_confirm_fresh_72_readout.json"
cmp "$mp_opsd/direct_propagation_confirm_fresh_72_readout.json" "$readout/direct_propagation_confirm_fresh_72_readout.json"

# 384-run matched coefficient-prior readout
ref_dir="$readout/referee"
cp -a SC-OLH-KG/paper_artifacts/v2_or_gpfta_referee_ablation_v1 "$ref_dir"
PYTHONPATH=frozen_referee/SC-OLH-KG:SC-OLH-KG:scripts python -m v2_or.dispatch.summarize_gpfta_referee \
  --manifest frozen_referee/SC-OLH-KG/v2_or/manifests/v2_or_gpfta_referee_ablation_v1.json \
  --campaign-dir "$ref_dir"
cmp SC-OLH-KG/paper_artifacts/v2_or_gpfta_referee_ablation_v1/referee_ablation_readout.json \
    "$ref_dir/referee_ablation_readout.json"

# 432-run single-slot quadrature readout
ind_dir="$readout/indep"
cp -a SC-OLH-KG/paper_artifacts/v2_or_kg_quadrature_confirm_v1 "$ind_dir"
PYTHONPATH=frozen_independent/SC-OLH-KG:SC-OLH-KG:scripts python -m v2_or.dispatch.summarize_independent_gpfta \
  --manifest frozen_independent/SC-OLH-KG/v2_or/manifests/v2_or_kg_quadrature_confirm_v1.json \
  --campaign-dir "$ind_dir"
cmp SC-OLH-KG/paper_artifacts/v2_or_kg_quadrature_confirm_v1/independent_panel_readout.json \
    "$ind_dir/independent_panel_readout.json"

# Saved query-diagnostic receipts and deterministic unit tests
PYTHONPATH=SC-OLH-KG:cluster_archive_tools python summarize_eligible_prefix.py \
  SC-OLH-KG/paper_artifacts/v2_or_gpfta_review3_v1/eligible_query_receipts.json \
  --output "$readout/eligible_query_readout.json"
cmp SC-OLH-KG/paper_artifacts/v2_or_gpfta_review3_v1/eligible_query_readout.json \
    "$readout/eligible_query_readout.json"
PYTHONPATH=SC-OLH-KG:cluster_archive_tools python -m pytest -q test_cascade_prefix.py test_eligible_prefix.py
```

Scripts in `cluster_archive_tools/` (`read_u3_replay.py`, `summarize_terminal_replay.py`, etc.) document how compact receipts were extracted from raw per-job trajectory archives (see `U3_REPLAY.md`).

### Optional replay of the 24 corrected states

Use a fresh copy of the supplement on a compute worker and install the dependencies above; both the bundled fitted priors (`SC-OLH-KG/paper_artifacts/v2_or_u3_confirm_v1/source_bundles/{Queueing_CrossHorizon,Traffic_Ingolstadt}/prior_default.pkl`) and `SC-OLH-KG/data/ingolstadt21/decision_space.json` are already in place. This replay spends search calls and integration time. The routine summary commands in Section 2 read the saved receipts directly.

```bash
git apply scripts/eckg_reference_diagnostic.patch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
prosp=SC-OLH-KG/paper_artifacts/v2_or_eckg_sure_confirm_v1
replay=$(mktemp -d)
python scripts/run_eckg_reference_validation.py describe --out-dir "$replay"
python scripts/run_eckg_reference_validation.py worker --out-dir "$replay" --start 0 --end 12 --workers 1
python scripts/summarize_eckg_reference_correction.py pack --corrected-dir "$replay" \
  --original-dir "$prosp/eckg_ref_val" --output "$replay/states.json"
python scripts/summarize_eckg_reference_correction.py summarize \
  --states "$replay/states.json" --output "$replay/corrected.json"
```

## 3. Restore pinned upstream inputs and run full unit tests

Fresh simulation is a distinct workflow requiring the execution environment and additional data. The four historical source logs under `SC-OLH-KG/paper_artifacts/v2_or_u3_confirm_v1/source_bundles/*/archive.json` come from the U3 companion archive. The original stage 0 of `run_rev10_or_complete_study.py` also generated six facility source logs and fitted comparison models. The anonymous bundle supports the saved-result checks above without replaying those stages.

Restore the 2017--2019 compact ENTSO-E OPSD archive from the official release (or pass `--csv` / `--prepared` for a local verified copy), run the complete `v2_or` test suite (including Fisher-whitened `SURE` and `EC-KG` dual-VOI tests), and verify the data loader:

```bash
python restore_review_inputs.py opsd
(cd SC-OLH-KG && PYTHONPATH=. python -m pytest -q v2_or/tests)
python verify_inputs.py
```

Reconstruct the pinned RESCO `Ingolstadt21` network and route XMLs (`SC-OLH-KG/data/ingolstadt21/data/`) and verify the microscopic `libsumo` 1.22.0 adapter with zero simulation calls:

```bash
python restore_review_inputs.py resco
python -m pip install -r requirements-live-sumo.txt
export SUMO_HOME="$(python -c 'from sumo import SUMO_HOME; print(SUMO_HOME)')"
INGOLSTADT21_SUMO_BACKEND=libsumo python verify_inputs.py --live-sumo
```

## 4. Recompile the LaTeX manuscript and verify Lean 4.31.0 proofs

Install `informs4.cls` and `informs_Logo.pdf` from the official INFORMS *Operations Research* author template ZIP ([INFORMS LaTeX style files](https://pubsonline.informs.org/authorportal/latex-style-files)), then compile with pdfLaTeX and BibTeX. The splitter locates the companion title in the compiled PDF and retargets its links.

The reference PDFs used Ubuntu 22.04.5, pdfTeX 1.40.22 (TeX Live 2022/dev/Debian), LaTeX2e 2021-11-15 patch level 1, newtxtext 1.705, BibTeX 0.99d and PyMuPDF 1.27.2.2. Template SHA-256 values are listed below.

```text
82bc064ab2540b5bd11ad8804330fcd9ffc5b420fe6ebe9dfa9ab6b29f8349aa  informs4.cls
fb3afb44b470f0d54463e894a990d2a375cd67a70997d98c1dd35a1df094aa0c  informs_Logo.pdf
```

Changes in TeX packages, fonts or map files can affect glyphs, pagination and links. Check the archive manifest, offline statistics and generated tables and figures separately from the integrity of the split and the rendered pages of the supplied PDFs. `-recorder` lists the inputs used on your machine.

```bash
export SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1
python restore_review_inputs.py informs --zip opre-template.zip
(cd SC-OLH-KG/manuscript_v2_or &&
  pdflatex -recorder -interaction=nonstopmode -halt-on-error main_or.tex && bibtex main_or &&
  pdflatex -recorder -interaction=nonstopmode -halt-on-error main_or.tex &&
  pdflatex -recorder -interaction=nonstopmode -halt-on-error main_or.tex &&
  pdflatex -recorder -interaction=nonstopmode -halt-on-error main_or.tex)
python -m pip install 'PyMuPDF==1.27.2.2'
python SC-OLH-KG/manuscript_v2_or/split_review_pdf.py SC-OLH-KG/manuscript_v2_or/main_or.pdf ./review-pdfs
```

Verify all 24 mechanized declarations in Lean 4.31.0 (`proof/lean-toolchain` and `proof/lake-manifest.json`):

```bash
cd proof
lake exe cache get
lake -Kjobs=1 build
lake env lean SCOLHKG/V2ORProofInterface.lean
```
