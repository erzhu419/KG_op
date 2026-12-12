# Double-Anonymous Reviewer Replication Package

Standalone, double-anonymous verification package accompanying the manuscript
**"When Does Conformal Localization Pay in Repeated Mixed-Integer Optimization?"**.
All host paths, account identifiers, worker hostnames, source-repository commit hashes, and internal scheduler metadata have been stripped.

## 1. Quickstart (Single Fail-Closed Command)

Requirements: Python `>= 3.10`, `numpy`, `scipy`, `matplotlib` (`matplotlib` is imported lazily and is not required under `--verify-only`).

```bash
python3 reproduce_all_tables_and_figures.py
```

In strictly read-only environments (no writable home/Matplotlib cache or output directory), run:

```bash
python3 -B reproduce_all_tables_and_figures.py --verify-only
```

All validation checks use explicit exceptions (zero Python `assert` statements), so running under `PYTHONOPTIMIZE=1` or `python3 -O` cannot weaken or bypass any gate. Running this command from any clean copy of `replication_package/` executes strictly package-relative, fail-closed checks:

1. Verifies all 31 required data files, the pinned SHA-256 digest of `data/study2_execution_SHA256SUMS.txt`, and **2,131** unique valid SHA-256 manifest entries (the 12 internal worker hostname substrings in receipt filenames were anonymized `worker01..06` while all 2,131 SHA-256 file digests are preserved verbatim).
2. Recomputes **Table 2** directly from the 48-target Study 2 ID vectors, verifying all **13/13** primary component estimates, $t$-statistics, degrees of freedom (`df = 47` on all 11 paired rows; exact Welch `df` on both interaction rows), and one-sided $p$-values (relative tolerance for tiny $p$-values), all **4** global Holm-adjusted $p$-values, the 10,000-resample target-level bootstrap floor (`4/10,001 = 0.0004`), Welch 95% CIs, and all **4/4** prespecified secondary contrasts (`df = 47`).
3. Recomputes **Table 3** and **Tables EC.9–EC.10** across all 288 Study 2 evaluation blocks, enforcing exact 10-arm set equality per family before iteration, verifying all **20/20** archive-specific ID $Y_{\mathrm{primary}}$ means, all per-archive ID ($n=48$) and OOD ($n=12$) exact two-sided 95% Clopper–Pearson intervals, fixing intensity means, and `OptSet-Coord-EB+B0` total (`191 GOOD, 0 BAD, 0 AMBIGUOUS, 97 uncertified`).
4. Audits **Table EC.8** directly against all **6/6** offline calibration diagnostics (`data/stage2_diag/{mmcn_p1,mcnf_b}_archive_{0,1,2}_diag.json`), including offline Archive 2 (`MMCN_P1` Archive 2: `34/60` EB probe improvements).
5. Writes table_policy_horizons.csv for consolidation under half training allocation. It checks the first integer horizons with and without reference costs, the change if Equiv is available, and the continuous three-way tie under an added charge per non-global proof. Recomputes **Table EC.11** over exact archive set `{0, 1}` (both 50% and 100% training attribution for `OptSet-Coord-EB` and `CS-WarmLocPred`, plus `OptSet-Coord-Equiv`, `Witness-Coord-EB`, and `OptSet-EB` probes vs. `Witness` `25.4 / 55.3` targets) from unrounded IEEE-754 per-archive ID means and exact offline cost scalars (`data/study2_per_archive_id_means.json` + `stage2_diag/*.json`).
6. Independently sums all **229** sanitized individual compute receipts (`data/study2_receipts_229.json`), cross-checks them against both embedded family receipt arrays and `data/study2_receipt_summary.json` (`28.09552 h` pre-target, `16.83051 h` confirmation-phase, `44.92603 h` paid total, `35.32481 h` completed item-wall, and every stage subtotal).
7. Audits **Study 1** cell-by-cell under explicit `[COPIED SEALED SUMMARY CHECK]` tagging: **Table 1** (all 6 Panel A confirmatory rows + all 4 Panel B exploratory rows + direct 144-target recomputation of `Agg-Loc (YA)` vs. `Nearest-Context` $p = 0.4419$), **Table EC.3** (all 10 arms × Primary & Mixed including `N_BE_full`), **Table EC.4** (all 8 archives × 8 columns), **Table EC.5** (all 8 cell × arm rows including `Nearest-Context` 287/288 and 284/288), **Table EC.6** (all 8 rows including Ep. 0 certification rates), and **Table EC.7** (all 4 CFLP grids G1–G4 across all displayed columns).
8. Replays the eight subsequent calibration blocks and the two paired tests.
9. Writes **10** reproduced CSV tables to `output_tables/` and lazily invokes `generate_figures.py` to generate **4** vector PDFs and **4** PNGs (`fig1_localization_vs_stopping`, `fig2_study2_contrasts_and_arms`, `fig3_three_regime_and_safety`, `fig4_paired_scores`) in `output_figures/`.

## 2. Package Contents

```text
replication_package/
├── README.md
├── reproduce_all_tables_and_figures.py      # Fail-closed verification (zero asserts), table emission & figure generation
├── verify_calibration.py
├── verify_first_receipts.py
├── verify_discovery.py
├── verify_shift.py
├── verify_diagnostics.py
├── verify_probe_timing.py
├── verify_rank_ratio.py
├── verify_prospective.py
├── verify_blocks.py
├── verify_erasure.py
├── verify_interleave.py
├── verify_fixed_replies.py
├── generate_paired_figure.py                # Figure 4 from paired scores
├── generate_figures.py                      # Package-relative vector PDF/PNG generator (Figures 1-3)
└── data/
    ├── calibration_indices.json
    ├── witness_padding.json
    ├── diagnostics.json
    ├── discovery.json
    ├── protocols.json
    ├── probe_timing.json
    ├── blocks.json.gz
    ├── block_protocol.md
    ├── prospective.json
    ├── prospective_protocol.md
    ├── sioux_topology.json
    ├── first_receipts.json
    ├── optionc_study2_global_holm_summary.json
    ├── optionc_study2b_mmcn_confirmation_summary.json
    ├── optionc_study2a_mcnf_confirmation_summary.json
    ├── optionc_study2_breakeven_audit.json
    ├── optionc_study2_confirmation_gate.json
    ├── study2_per_archive_id_means.json     # Unrounded IEEE-754 per-archive x split x 10-arm stats + exact EC.11 cost scalars
    ├── study2_receipts_229.json             # All 229 sanitized individual Study 2 compute receipts
    ├── study2_receipt_summary.json          # Reconciled stage & gate compute subtotals
    ├── study2_execution_SHA256SUMS.txt      # Pinned 2,131-file SHA-256 manifest (12 receipt worker names anonymized)
    ├── stage2_diag/                         # All 6 offline calibration diagnostics (Archives 0, 1, 2 x 2 networks)
    │   ├── mmcn_p1_archive_{0,1,2}_diag.json
    │   └── mcnf_b_archive_{0,1,2}_diag.json
    ├── phase1b_tracka_confirmation_summary.json
    ├── phase1b_tracka_v2_diagnostics.json
    ├── phase1b_tracka_v2_reporting_addendum.json
    └── path2a_dev_gate_summary.json
```

## 3. Transparent Four-Tier Audit Scope

Consistent with the manuscript's Data and Code Availability statement and Electronic Companion Section EC.7:

1. **Directly recomputed from archived vectors, per-archive block aggregates, diagnostics, and 229 receipts:** Table 2 (all 13 primary components, Holm tests, 10,000-resample bootstrap, and 4 secondary contrasts), Table 3, Tables EC.8–EC.10, the 229-receipt compute ledger, and Figures 2–4. Figure 4 pairs the two archives by target, then sorts each control separately. The grid control is exploratory.
2. **Copied sealed Study 1 summaries:** Study 1 Table 1 and Tables EC.3–EC.7 are verified cell-by-cell against packaged sealed CFLP summaries (clearly tagged `[COPIED SEALED SUMMARY CHECK]` in script output; the 144-target `Agg-Loc (YA)` vs. `Nearest-Context` contrast is recomputed from packaged per-target paired differences).
3. **Explicit cost-allocation scenarios:** Table EC.11 uses unrounded IEEE-754 per-archive ID savings, exact archive reference and calibration walls, and documented 3-archive-averaged neural/LSTM training times under both 50% and 100% joint-training attribution.
4. **Illustrative schematic & non-replayed callback histories:** Figure 1(a) plots illustrative schematic curves rather than empirical solver traces. Compact Study 2 block records retain discovery endpoints, certificate timestamps/objectives, $B_0$ forward-only trigger flags, and receipts; full intermediate MIP callback traces were not archived and cannot be replayed from summary files alone.

## 4. Negative-Control Verification

Every negative control below exits non-zero under both ordinary Python and `PYTHONOPTIMIZE=1 python3 -O`:
- Removing any `data/stage2_diag/*.json` file or `data/study2_execution_SHA256SUMS.txt`;
- Replacing `data/study2_execution_SHA256SUMS.txt` with 2,131 repeated copies of its first valid line;
- Perturbing `data/study2_receipt_summary.json` (`n_receipts = 1`, `total_eff_h = 999.0`);
- Adding `+1.0 s` to `MMCN_P1` `CS-WarmLocPred` discovery times;
- Replacing `CS-Cold` with a second `Cold-Start` in `arm_order`;
- Deleting Archive 1 from `optionc_study2_breakeven_audit.json`;
- Changing `H_III_1/vs_Cold` `df` from `47` to `1`, or perturbing Study 1 EC.4/EC.5/EC.7 cells (e.g., EC.5 Primary ID `NearestContext-LPComp` 1% count from `287` to `0`).

## 5. Post hoc checks of the two network studies

Run `python3 -O -B verify_first_receipts.py` and `python3 -O -B verify_calibration.py` for the full JSON diagnostics. Both run inside the main verifier. Normal reproduction writes their results to `output_tables/posthoc_checks.json`. The two additional projections link each record to its original file digest in the archived manifest. Checking these digests in the package verifies the links. Only re-export from the unbundled original files checks those bytes. No original model or intermediate solver trajectory is needed here.

The first projection names its columns. It preserves the first certificate, reported wall time, controller stop reason, fixed-variable count and witness retention where recorded. The checker reconstructs all primary scores and all paired target vectors. It distinguishes statistical stopping from a deterministic proof with the controller enabled. It tests the one-unit-in-the-last-place reference inversion with both interval endpoints ordered outwards. The means conditional on both arms succeeding are descriptive and outcome-selected.

The six rows in witness_padding.json contain the archived EB continuous score at rank 58 and counts of verified and missing witnesses. Each is tied to the source archive digest in the sealed manifest. The two extremes of the possible score after removing numerical padding give the same witness cutoff in all six cases. Only a bound on the number of record-level improvements is available. Individual continuous scores are absent.

Each calibration row gives the network, archive, calibration ordinal, source digest, initial witness index, refined index, recorded service seconds and ordered pairs of probe index and result. Index 15 means the full domain. The checker replays bisection and counts retained queries in descending order of initial index with ordinal tie-breaking. It never consults a withheld result in choosing the next query. The certificate minimum uses all outcomes in hindsight and counts whole records. It gives no time guarantee. Recorded seconds on a subset of tasks are a retrospective accounting exercise. Reordering actual solver calls can change their outputs under deadlines. Archive 2 contributed calibration data only.

## Additional diagnostics and their limits

The anonymous package includes 31 frozen data inputs. The main command also emits `output_tables/posthoc_checks.json`. The verification-only mode runs the same calculations without writing files. For the corresponding numerical sections run the modules directly with Python 3.10 or newer. The shift audit also needs SciPy.

- `verify_shift.py` uses the two sealed Study 1 summaries for the prespecified secondary spatial shift margins. The paired intervals and one-sided target bounds were chosen after the experiment. Each arm found an acceptable solution in 576 of 576 runs. Global proofs total 104 for the dynamic arm and 576 for cold search.
- `verify_discovery.py` checks both discovery times for 10 arms in each of 288 blocks against 40 ID vectors and 120 split means. All 20 ID discovery integrals use pooled blocks. We check the original 0.01-second trapezoids against the archived values and integrate the empirical steps exactly as a sensitivity analysis. Only two of the 24 MMCN corridor blocks triggered the safeguard. Neither delivered a certificate. The additional certified block had no trigger.

- `verify_probe_timing.py` checks the full 2,665-probe offline timing projection. Each row contains the original record digest and reference lower bound followed by EB, equivariant and LP triples of initial index, final index and ordered probes. A probe stores index, elapsed seconds, outcome, feasible upper bound and lower bound. The checker reclassifies every probe after ordering the endpoints outwards. It then discards a late success and every subsequent probe in its search. Late exclusions already take the unresolved branch.
  It also brackets the exact score cutoff on the deployed mask grid using exclusions and verified witnesses, repeating the check without inverted EB bounds. This does not revalidate primal vectors, dual validity or an optimizer run.
- `verify_rank_ratio.py` checks the fixed-vector competitive bound in 7,994 tiny cases, counting whole records at equal cost. It checks the priced extension on 98 binary inputs with independent minimax trees for 20 combinations of prices, ranks and answers, and on 96 nonbinary prefix examples. It also evaluates the six calibrated witness vectors of EC.12. Recorded seconds describe the realized probes. No actual parallel speedup follows from skipping records in a replay.
- `verify_diagnostics.py` checks the 192 gridded blocks, the 60 calibration and 24 evaluation cases on a different topology, and separate follow-up shard charges. Its input contains first claims, bounds, mask checks, arm sharing and explicit source hashes. Table means are computed from unrounded observations. A positive signed difference favors the first named arm. Paired wins count targets after averaging the two archives. The deployment digest commits to the code and inputs used for the follow-up. Only hashes of the original models and reference files are provided. This is a record-level audit. Model fitting, feature extraction, the original solver events and response times cannot be regenerated from this packet.

The same module reconstructs the additional Study 2 tables and sensitivities in the diagnostic section. In its JSON, `grid[network].service.arms` cross-tabulates first receipt type and audit outcome for all ten arms and gives mean execution times, primary scores and scores requiring a GOOD deterministic global first receipt. Missing counts in the cross-tabulation denote zero. Rejected runs receive 30 seconds without resumption. The contrasts in `service.eb_vs` are control minus EB. Slopes multiply changes from 30 seconds per failed outcome and zero per non-global receipt for a hypothetical extra audit. Break-even prices for absolute differences hold offline costs equal. For the 25% comparison add the common cost per target times the reported slope to the limit at zero common cost. A negative limit rules out the margin even without extra audit fees. Negative prices are algebraic roots outside the nonnegative range. Neither online verification nor a new time limit was tested.

Archive entries distinguish fresh grid calls from reused measurements, and subtract the actual EB probe charge from 48 continuous-witness score differences at parity pricing. `excess` summarizes excess time over the requested ten seconds, conditioning quantiles on late returns. `rank_sensitivity` gives zero-based grid indices at ranks 57 through 60 (15 denotes the full domain). It counts outcomes after restoring each refined index in turn to its padded initial value and reselecting rank 58. Nested masks bound mean fixing at unmeasured thresholds between observed counts, zero and the number of arcs. These bounds do not impute solution times.

The gridded control is post hoc. A matching reconstructed mask shares a historical measurement. Remaining calls were timed in a later batch. Original mask bytes were not stored. The external example uses only zero-based endpoints and lengths from the [Sioux Falls network](https://github.com/bstabler/TransportationNetworks/blob/92e7aa569cb0c8836de159f099228b7cdfc50694/SiouxFalls/SiouxFalls_net.tntp) maintained by Transportation Networks for Research. Demands, capacities, costs and OD pairs are synthetic. Both local thresholds default to full search. The three labels share one actual solve per target and provide no comparison of independently timed restrictions. The execution-status count uses distinct calls. We also validate the exclusions against the smaller recorded endpoint wherever both bounds are finite.


## Internal plans and timing

The study protocols were set internally. The scientific excerpts in `data/protocols.json` preserve the original wording and notation. Study 1 includes the statistical plan (excluding an administrative decision after failure), the shift specification, and both launch specifications resolving the test choice. The first attempt stopped after target access. The protected arms received a larger teardown buffer for the complete restart. Test specifications match across attempts and the first attempt remains charged. The internal incident report gives 1,200 initial runs, including 722 unprotected runs. Its four partially completed protected arms had 119, 120, 116 and 123 runs (portfolio, dynamic, epoch-matched and monolithic), with 2, 3, 5 and 0 reservation failures, respectively. The report documents arm-level timing and failures. The package cannot reconstruct the full set of information viewed at interruption. The ledger excerpt supports the 10 reservation failures in 478 protected runs and the charge. The original identifier for the test uses the word “exact” for the formula. Its sampling reference is an approximation. Study 2 includes the cohorts, arms, endpoints and tests from the written plan, plus the four secondary tests in the contemporaneous analysis code. Only the first two secondary comparisons were named explicitly in the written plan. The early operating amendment and the final cohort decision are described separately in the paper.

Study 1 bootstrap intervals are secondary robustness checks. Study 2 family summaries also retain the optimistic and raw time scores and pooled target-level risks.

The checker links the Study 1 manifest digest to the stored result and checks the internal date order against the study summaries and Study 2 target lock. Source document hashes refer to retained originals. The extracts and timestamps are author-supplied. They do not constitute independent registration or prove the date of first access. Follow-up outcomes, grid comparisons, ranking analyses and transfer were outside the two original hypothesis families. The planned descriptive breakdown by binding status cannot be recovered from the released Study 1 summaries.

### Prospective comparison on a single archive

The protocol excerpt in data/prospective_protocol.md was fixed internally before generating the new cohorts. It covers 60 calibration cases and 48 independent targets on the previously selected consolidation graph. It is a diagnostic outside the two original study families. The main script calls verify_prospective.py and writes the result under prospective in posthoc_checks.json. The verifier can also run alone with the Python standard library.

The data include the calibration predictions, initial witnesses, returned direct candidate summaries, probe sequences, first service receipts, realized masks, independent reference bounds and anonymized charges. The verifier checks input digests, replays acquisitions, reconstructs certificate grades and compares scores within targets. Positive contrasts favor the stated bisection policy. The cost sensitivity restores marginally rejected direct candidates only to recompute a hypothetical cutoff. It supplies no timings for that altered rule.

The reported acquisition charge sums policy times across records. The scheduler bills allocated workers times elapsed shard time including idle time. Each economic comparison attributes the shared reference and prediction time once. The resource ledger counts that work once across the experiment. Model files, raw solver event traces and continuous flows are not included. The audit cannot independently solve the MILPs, validate flows from scratch or regenerate the reported wall times. Each calibration cost is a single observation.

In the main script, `prospective.inner_set_certificate` uses only witnesses and ordered exclusion bounds, omitting one inverted bound. It records how many entire records can lose their evidence while the remaining endpoints still determine rank 58. The record count stays at 60. This calculation assumes the remaining primal and dual evidence is valid. The cost sensitivity in `posthoc_whole_records` reports indices only when the direct cutoff changes.

`prospective.posthoc_prices` compares the common charge with the 30-second ceiling, reprices restricted first claims without a second attempt, and gives the earliest horizons that could beat a score of 30 at fixed observed means. No cold search or retrieval was timed on these targets. The nominal paired intervals treat calibration charges as fixed and use 48 target blocks. Both the early whole-record comparison and the initial grid comparison reuse service measurements. The earlier five-policy check distinguishes pooled equal offline prices from the archive-specific cost of an incorrect claim.

### Recovering the rank with incomplete evidence

Run `python3 -B verify_fixed_replies.py` for the eight fixed panels. The main script includes this output in `fixed_replies` in posthoc_checks.json. The panel names follow the EB archive table, then Sioux Falls and the pilot full-bisection calls. Indices 0 through 15 correspond to the original mask grid, with 15 the unrestricted fallback.

- `orders` compares two existing virtual orders and their shared probes under unit prices. The lead is computed entirely from the initial upper indices. The comparison without that lead is `cold_merged`. Durations are summed only after choosing the prefixes. They exclude record overhead. The pilot comparison uses the full bisection log throughout. The separately timed sequential run is never used to fill out the full log.
- In `pilot_contrasts` both orders draw probe prices from that full log, excluding overhead. Savings per job are whole minus sequential, first at a common service score, then adding the observed full minus sequential score difference. Neither value measures a fresh execution of whole-record stopping. The separate sequential trace supplies its own probe time, total time and support counts for the rank certificate.
- `recorded` bounds the procedural result, counting an unresolved probe as a failure. `inner` uses only the original witnesses and ordered, on-time supporting bounds. Unknown replies are paid for but add no evidence. Each calculation shows the baseline, loss of all evidence for any one record, and loss only of refinements with the initial witness copy retained. Positions and ranks never change. The two extremes may come from different losses.
- Each minimum is computed separately from the available prefixes with hindsight. A null cost means the evidence cannot pin the rank under the specified loss model. Recorded probe seconds do not establish times under rescheduling. The single-loss counts are sensitivities, with no assumed distribution of failures.

## Eight new calibration blocks

The pilot above is separate. The protocol in `data/block_protocol.md` was fixed internally after the pilot and before any of these new draws. It conditions on one selected network and the original predictor. Whole finishes a record before retesting the rank. Partial retests after each probe. Grid pays for the same initial reference and prediction but buys no probes. All three service scores are measured separately, including equal cutoffs.

Run `python3 -B verify_blocks.py` to check the compressed packet digest, 480 reference summaries, eight pairs of calibration streams, 384 target triples, first claims, validity labels, masks, retained reference vectors and shard charges. The main command also emits `output_tables/block_checks.json` and `output_tables/table_eight_blocks.csv`. Costs are seconds per target except for block totals labeled as such in the protocol and the resource ledger in hours. In the JSON, `shared_s` and `acq_s` are block totals. Resource charges include the grading runs. The policy loss excludes grading. An empty difference cell in the CSV denotes the baseline Partial.

Positive control-minus-Partial values favor Partial. The primary comparison uses eight calibration draws, each with 48 subsequent targets. At least seven strict wins and a positive mean are required separately against both controls. Ties count as nonwins. The intervals are nominal paired t intervals with seven degrees of freedom. A shared timing environment may induce dependence. The rule does not test a population mean, equivalence or the probability of beating both controls on the same draw.

This is a replay of compact measurements. The verifier checks primal residual summaries, ordered queries and seal identities. It cannot independently reconstruct original flow vectors, lower bounds, target predictions, missing earlier solver events, execution chronology or wall times. Unrestricted fallback is timed when selected. There is no separate cold comparator spanning all eight blocks. The diagnostics include matched BAD counts and a post hoc check of the no-hit formula for the recorded paths.

The diagnostic fields also report the recorded objective values, restricted bounds and reference disagreements on each BAD target. They measure severity under the stored bounds. The primary loss still charges every BAD claim 30 seconds.

The main command prints the original pilot's mean reference time and common cost per calibration case. The block checks include the corresponding means for the eight fresh calibrations. The post hoc inversion check only recomputes initial indices from already stored values. It gives a win ceiling if all affected blocks change in Partial's favor and every other result stays fixed. No counterfactual service times or new solver replies are imputed.

In the block protocol the original audit refers to the first-claim score and its 30-second horizon. As in the pilot, event times are grouped by exact equality. The run allows a one-ULP inversion at a claim and caps the lower endpoint at the incumbent. The verifier reads those capped bounds and checks the restricted or global gap and the 2% grading inequalities directly, without the outward slack of Study 2. An invalid reference cannot yield GOOD or BAD. Logged solver exclusions are status checks only.

The post hoc field 'posthoc_common_price' holds every service score fixed. It multiplies both measured incremental acquisition totals, including overhead, by one common nonnegative factor. The code forms exact fractions from the recorded floats and checks strict wins at each zero crossing and in every intervening interval, including the last unbounded interval. Displayed coefficients are rounded. The simultaneous count covers blocks won against both controls. It is descriptive and does not replace either prespecified comparison.
