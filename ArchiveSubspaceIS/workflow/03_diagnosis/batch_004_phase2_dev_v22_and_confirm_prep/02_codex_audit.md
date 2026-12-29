# Independent forensic audit — v2.2 development and confirmation

**Verdict — NEEDS_FIX**

**3 P0 blockers, 7 P1 high-impact findings, and 4 P2 minor findings.**

The frozen estimator, matched-axis comparators, primary-only selection, and principal statistical calculations are substantially correct. The remaining blockers concern sealed-data custody and single-shot confirmation authorization.

**Recommendation:** Hold the prospective development sweep until the development integrity findings are resolved. Keep sealed confirmation locked until all P0 findings are resolved.

## 1. Audit scope and evidence

| Item | Verified result |
|---|---|
| Branch | `paper8/archive-subspace-is` |
| Merged HEAD | `ce3fbee3294392b3fcdac4e265a006c5dde23d4e` |
| Pre-implementation baseline | `9559eff0` |
| Requested implementation files | All 9 inspected |
| v2.2 manifest SHA-256 | `b9e8e74615bce6924b638f424997d400d3b63c344d17ca9e61a6b4f3aa65ee03` |
| Confirmation manifest SHA-256 | `4df7b1cb399195986aecc82e4087ee9b530937e034e8542254d301fa6ee7a4d2` |
| Audit execution | Read-only source inspection and guarded, in-memory synthetic checks |
| Files modified | **Zero** |
| Sealed assets opened during this audit | **Zero** |

I inspected both frozen manifests and the complete R3 amendment. Where implementation prompts conflict with the frozen manifests, I treated the manifests as authoritative.

The available local interpreter was Python 3.10.12 with NumPy 2.2.6 and SciPy 1.15.3. I did not execute the full pytest suite, the prospective development sweep, or live cluster jobs because those operations would write files. All numerical checks below used in-memory inputs with filesystem writes disabled.

---

## 2. P0 — Blockers

### P0-01 — Confirmation receipts do not establish a complete authorized release

**Locations**

- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:64–129`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:132–138,360–374`
- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py:91–100,817–843,861–877`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py:26–41,57–58`

**Failure mode**

`verify_confirmation_unlock()` accepts a summary based on three assertions:

- Protocol version equals `2.2`.
- `all_passed` is literally `True`.
- `primary_arm` equals `focused_G_C_sqrt`.

The independently loaded predictor undergoes numerical shape validation. The verifier does not establish that the predictor came from that promoted development batch.

Missing validation includes:

- `full_dev_design` and the individual G1–G5 outcomes.
- Smoke status and development provenance.
- Agreement between predictor and development source hashes.
- Exact frozen predictor identity and complete feature set.
- Successful rehearsal, explicit execution intent and live reservation before receipt issuance.

The CLI performs additional checks later, but the public loaders accept the receipt directly. The tests explicitly demonstrate acceptance of a minimal synthetic summary and an independently constructed predictor.

**Impact:** The receipt alone cannot establish that all confirmation preconditions have been satisfied.

**Minimal fix:** Create a single release-validation path that verifies the complete promotion evidence, pinned manifests, development provenance, predictor digest, matched rehearsal and live reservation before issuing a loader-accepted receipt. Separate synthetic test receipts from production authorization.

### P0-02 — The single-shot reservation is scoped to a directory

**Location**

`ArchiveSubspaceIS/scripts/run_sealed_confirmation.py:817–858`

**Failure mode**

The reservation is stored at:

```python
args.v22_summary.resolve().parent / ".sealed_confirmation_v1.json"
```

The stage history is stored under the selected output directory.

Consequently, the same promoted release relocated to another directory receives an independent reservation namespace. The implementation cannot enforce the manifest's global `max_live_confirmation_runs = 1`.

The retry mechanism also accepts any nonempty incident description without establishing that the prior interruption was an infrastructure failure.

**Impact:** The registered single-shot experiment can acquire multiple independent execution histories.

**Minimal fix:** Use a canonical, persistent reservation registry for this confirmation protocol. Bind the authorized release digest, predictor digest, output directory, seeds and code identity to one record. Maintain explicit preparation, execution, completion and documented infrastructure-interruption states.

### P0-03 — KF49 gap exclusion does not satisfy the literal no-access requirement

**Locations**

- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:294–357,360–380`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/kf49_nonlinear.py:67–87,101–106,131–144`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json:55–58`

**Failure mode**

The requested-interval validator is correct. I independently checked all **2,557 calendar dates** in 2011–2017 in both modes. Every date was rejected.

However, the live CSV reader traverses the historical value-weighted block and explicitly reads each preceding eight-byte date key. For records preceding 2018 it executes:

```python
stream.seek(field_bytes, os.SEEK_CUR)
```

For a compressed `ZipExtFile`, forward seeking can consume already-decompressed bytes or invoke additional reads. This behavior is visible in the installed Python 3.10 implementation at `/usr/lib/python3.10/zipfile.py:1089–1113`.

Furthermore, the ZIP authentication routine reads the complete compressed container.

**Important distinction:** I found no evidence that gap returns are parsed into numerical observations or included in the covariance. The implementation does prevent their statistical use. It cannot guarantee literal physical nonaccess to the gap observations.

I classify this as P0 under the manifest's explicit **“NEVER accessed”** requirement.

**Minimal fix:** Provision separately authenticated, independently prepared development and confirmation extracts that exclude the forbidden interval entirely. Pin their digests and date coverage prospectively. If the intended policy permits container authentication and decompression while forbidding numerical parsing, that distinction needs an explicit prospective protocol amendment.

---

## 3. P1 — High-impact findings

### P1-01 — Development G2 accepts an incorrectly inclusive IEEE-118 threshold

**Locations**

- `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:1433–1440`
- `ArchiveSubspaceIS/tests/test_v22_protocol.py:291–295,342–345`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json:110`

**Failure mode**

The frozen manifest specifies `ieee118_vs_omc_p_cv_and_cvar_gt: 2.0`. The implementation checks:

```python
2.0 <= value < np.inf
```

I independently reproduced an `all_passed=True` decision using the supplied synthetic evidence with both IEEE comparisons exactly equal to `2.0`.

The historical v2.1 runner at `scripts/run_phase2_dev_study.py:1083` used the strict comparison. R3 requires preserving that threshold.

**Minimal fix:** Change the development condition to `2.0 < value < np.inf`. Add a boundary regression test rejecting equality. Preserve the inclusive G3 and confirmation C2 thresholds, which have separate specifications.

### P1-02 — Development provenance omits the benchmark implementations

**Location**

`ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:228–235,575–600,834–837,897–911,1733–1745`

**Failure mode**

`source_provenance()` hashes the runner and five core modules. It excludes the benchmark implementations responsible for generating tasks, evaluating losses and constructing analytical truths:

- `src/archive_subspace_is/benchmarks/__init__.py`
- `src/archive_subspace_is/benchmarks/ieee_corrective_opf.py`
- `src/archive_subspace_is/benchmarks/kf49_nonlinear.py`
- `src/archive_subspace_is/benchmarks/supply_recourse.py`

Workers reconstruct tasks independently and compare their task IDs against prepared metadata. Changed benchmark behavior can retain identical task IDs and batch identities.

**Impact:** Prepared oracle banks and worker outcomes could originate from different simulator implementations without detection.

**Minimal fix:** Include all development benchmark dependencies and authenticated input identities in the preparation and batch provenance. Validate those identities before every worker and reduction stage.

### P1-03 — Development reduction can overwrite a frozen decision after shard contents change

**Location**

`ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:1733–1776,1803–1821`

**Failure mode**

The batch identity includes the configuration, prepared metadata and prepared-bank digests. It excludes the completed shard contents.

When a summary already exists, the reducer verifies the batch identity and then recomputes and overwrites the summary and predictor. A changed shard retaining valid dimensions and metadata can therefore produce a different promotion decision under the same batch identity.

**Minimal fix:** Record every completed shard digest and the exported predictor digest in the final release evidence. Reject subsequent mismatches. Return immediately when a completed release and all associated digests match.

The confirmation reducer already contains a useful partial implementation at `scripts/run_sealed_confirmation.py:907–912`.

### P1-04 — Reduced synthetic rehearsals qualify for live confirmation

**Locations**

- `ArchiveSubspaceIS/scripts/run_sealed_confirmation.py:119–145,793–806,817–829`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py:344–355`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json:33–34,57`

**Failure mode**

A rehearsal with `--smoke --use-kf49-fixture` can produce `dry_run_dev_passed=True`. The reservation checks accept that status when the code and predictor match.

They do not require the registered case57 digest, authenticated 1999–2010 KF49 observations or full rehearsal configuration. An alternate IEEE-118 rehearsal can also qualify.

The reduced smoke test correctly exercises the pipeline, but it provides insufficient evidence that both registered development fixtures work.

**Minimal fix:** Distinguish CI smoke success from release-eligible rehearsal success. Require the registered fixture identities, date window and prospectively specified rehearsal size for live authorization.

### P1-05 — OPF generator ranking differs from the frozen confirmation manifest

**Locations**

- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:187–211`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/ieee_corrective_opf.py:288–295`
- `ArchiveSubspaceIS/tests/test_confirmation_protocol.py:148–155`
- `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_confirm_v1.json:38`

**Failure mode**

The manifest describes generator ranking by maximum PTDF-weighted volatility. The implementation ranks by:

```python
np.max(np.abs(self._G), axis=0)
```

Here `_G = PTDF @ Cg`. The volatility calculation affects corridor ordering only.

The implementation follows the earlier Track 2 coding prompt, which explicitly requested this unweighted expression. The test repeats the same expression. A discrepancy remains against the frozen manifest.

**Impact:** Different generator rankings can alter the six reinforcement policies and the C4 decision endpoint.

**Minimal fix:** Resolve the specification prospectively. Define the exact generator sensitivity formula, apply it consistently to both grids and add a test where volatility weighting changes the ranking.

### P1-06 — IEEE-300 preparation assumes structural properties that MATPOWER does not guarantee

**Locations**

- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:144–175,246–268`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/ieee_corrective_opf.py:72–96,146–162`

**Failure mode**

The following are conditional risks established through code inspection.

| Assumption | Possible failure |
|---|---|
| Generator costs contain one row per generator | A second reactive-cost block causes a Boolean-mask dimension mismatch at `cost[active]`. |
| Generator linear cost is always column index 5 | Two-coefficient polynomial costs place the linear coefficient at index 4. |
| Every in-service branch has nonzero reactance | Division by zero can produce nonfinite susceptances and PTDF values. |
| The selected N−2 outage preserves connectivity | Vertex-disjoint edges with endpoint degree at least three can still constitute a cut set. |
| The reduced susceptance matrix is nonsingular | Islanding or unsuitable reference-bus structure can invalidate the solve. |
| Derated day-ahead dispatch is feasible | The deterministic 64-attempt limit can be exhausted. |

The positive-rating, zero-phase-shift and heat-kernel eigenvalue checks intentionally reject unsupported cases.

**Minimal fix:** Validate the supported MATPOWER schema, active-power cost block, polynomial degree, reactances, reference structure and post-outage connectivity before dispatch. Preserve an explicit failure if the registered outage is unsupported or the dispatch retry limit is exhausted. Avoid selecting a replacement outage after observing outcomes.

**I did not inspect IEEE-300.** These conditions establish possible failures, without asserting that the sealed case contains any of them.

### P1-07 — Development KF49 input authentication occurs after opening the configured path

**Locations**

- `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:126–133,238–253`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/kf49_nonlinear.py:135–144`
- `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:362–368`

**Failure mode**

The development runner explicitly checks the IEEE input filename and symlink status. The KF49 path is constructed under a configurable directory and opened before its identity is authenticated.

A misdirected filesystem link can consequently cause forbidden bytes to be read before the digest check rejects the input. The confirmation development loader contains an additional resolved-path restriction that the v2.2 development runner lacks.

**Minimal fix:** Apply a common pre-open input allowlist to both development loaders, validate resolved asset locations and reject inappropriate links before opening. Retain same-handle digest authentication.

---

## 4. Statistical and anti-cheating verification

### Frozen estimator and comparator fairness

**PASS**

Relevant code:

- `scripts/run_phase2_v22_study.py:45–84,306–314,610–656,1597–1608`
- `src/archive_subspace_is/gates_and_estimators.py:133–160,194–216,229–303`
- `src/archive_subspace_is/baselines.py:398–424,463–475`
- `scripts/run_sealed_confirmation.py:167–204`

| Parameter | Primary | Matched axis | Tuned axis |
|---|---:|---:|---:|
| Sign rule | `G_C_sqrt` | Identical | Identical |
| Pair masses | Normalized square root | Identical transformation | Identical transformation |
| Radius multiplier | 1.45 | 1.45 | 1.45 |
| Pilot cap | 4.0 | 4.0 | 4.0 |
| Pilot width | 0.35 | 0.35 | 0.35 |
| Integration scale | 1.15 | 1.15 | 1.15 |
| Pilot sizes | 16/24/24 | Identical | Identical |
| Activation thresholds | 3/4/4 | Identical | Identical |
| Fixed active defense | 0.10 | 0.10 | 0.10 |
| Clipped cross-fit CV | Yes | Yes | Yes |

Both axis comparators retain their own archive basis, fitted centers and masses.

I also verified:

- `focused_G_C_sqrt` is the sole promotion candidate.
- Automatic challenger promotion is disabled.
- `focused_G_C_adapt_alpha` is absent from the v2.2 arm matrix.
- Registered CE retains radius 1.20.
- Radius-matched CE is a separately labeled sensitivity.
- Q75 radii use original antipodal cluster membership before shrinkage and capping.
- The legacy fitting API retains its two-element return signature.
- Pilot rows remain separate from fresh integration rows.
- The full-mixture likelihood calculation is preserved.

The supplied failing-primary/passing-challenger regression check passed independently.

### G1–G5

| Gate | Assessment | Evidence |
|---|---|---|
| G1 | **PASS** | Replay inequality, independent eight-block opposite references, separate lower/upper variances, probability and zero-mass diagnostics are correctly implemented. |
| G2 | **P1-01** | Direct paired harmonic bootstrap and strict LCL95 comparisons are correct. IEEE OMC equality boundary differs from registration. |
| G3 | **PASS** | Matched-axis harmonic VRF ≥ 2.0 on all three metrics in both required domains. |
| G4 | **PASS with P2 diagnostic limitation** | Balanced independent 48-task KF49 panel, paired relative TOST and registered IEEE/Supply regret intervals. |
| G5 | **PASS at implementation level** | Analytical certificates, orthogonality, unconditional CP limits, conditional strata, common-noise comparisons and unified shift conjunction are present. |

#### G1 — RU integrity

`scripts/run_phase2_v22_study.py:932–961,1111–1187,1399–1422`

The implementation correctly uses the block upper reference for \(L\) and the block lower reference for \(U\), with

\[
SE_X=\frac{1}{T}
\sqrt{\sum_t\left(\frac{s_{Xt}^2}{R_t}
+\frac{s_{0t}^2}{8}\right)}.
\]

The oracle variance is counted once per task. The upper statistic uses its own complete-replay variance. Full-bank sensitivity scores and the deterministic replay tolerance are implemented correctly.

#### G2 — Direct comparisons

`scripts/run_phase2_v22_study.py:354–377,964–994`

The bootstrap directly estimates the harmonic comparison using shared task indices, replay indices and oracle resamples across arms. Equal domain weighting follows from the three equally sized scalar panels.

I found no reconstruction of a direct comparison by dividing separate harmonic efficiencies.

#### G4 — Relative equivalence

`scripts/run_phase2_v22_study.py:257–271,1196–1209,1231–1262,1469–1495`

The KF49 decision panel uses targets 16–63, disjoint from scalar targets 0–11. Its eight odd-polarity patterns occur six times each.

The registered contrasts are implemented correctly:

\[
U_{.95}(D-0.15M)<0,\qquad
U_{.95}(-D-0.15M)<0.
\]

Both use paired task-level contrasts and \(t_{.95,47}\). The stochastic MC margin remains inside each contrast. Pair-intersection OMC is reported separately, and near-tie outcomes remain diagnostic.

#### G5 — Exact-null certification and shift safety

`scripts/run_phase2_v22_study.py:796–867,996–1058,1498–1585`

I independently recomputed the analytical certificates.

| Metric | Maximum certified ratio | Threshold |
|---|---:|---:|
| `p_raw` | 1.181580781 | 1.25 |
| `p_cv` | 1.182355562 | 1.25 |
| `cvar_99` | 1.229714638 | 1.25 |

**Analytical certificates passed: 27/27.**

The unconditional invariance procedure compares full hit vectors, proposal weights, effective defense and stage-two outputs. Targeted activating histories use separate validation streams and do not enter the unconditional abstention counts.

The empirical-shift implementation uses the required equal-task scale and conjunction:

\[
U_{.95}(x_G)\le1.25
\]

and

\[
U_{.975}(x_G-1)<0
\quad\lor\quad
\left[
U_{.975}(x_G-x_S)<0
\land
U_{.975}(x_G-x_Y)<0
\right].
\]

I compared its vectorized implementation with an independently expanded bootstrap using 20,000 draws, 320 replays, three synthetic tasks and changing shared oracle references.

**Maximum discrepancy across all 12 upper bounds was \(3.22\times10^{-15}\).**

The actual prospective empirical G5 outcomes remain unevaluated.

---

## 5. Cluster shardability and runtime safety

**PASS for partition correctness and Python compatibility.**

Relevant locations:

- `scripts/run_phase2_v22_study.py:786–793,871–912`
- `scripts/run_phase2_v22_study.py:1695–1776,1779–1821`

I enumerated the complete registered work plan through the actual runner functions in memory.

| Domain | Aligned | Exact null | Shift | Separate R&S | Total blocks |
|---|---:|---:|---:|---:|---:|
| IEEE-118 | 96 | 3 | 96 | 0 | 195 |
| KF49 | 12 | 3 | 96 | 96 | 207 |
| Supply-80 | 12 | 3 | 480 | 0 | 495 |
| **Total** | **120** | **9** | **672** | **96** | **897** |

| Verification | Result |
|---|---:|
| Shards | 96 |
| Shards containing 9 blocks | 63 |
| Shards containing 10 blocks | 33 |
| Distinct task/replay keys | 15,240 |
| Budget-specific replay keys | 38,040 |
| Distinct generated replay seed states | 38,040 |
| Missing replay keys | **0** |
| Duplicate replay keys | **0** |
| Scalar estimator executions | 399,480 |

Absolute half-open replay ranges and deterministic stream construction preserve pairing across methods. Reconstruction explicitly rejects missing, overlapping and misplaced blocks.

### Memory and compatibility

- Shift bootstrap uses chunks of at most `1024 × 320` replay indices.
- Oracle resampling uses chunks of at most `512 × 800` order statistics.
- The largest aligned replay-index array contains `2000 × 36 × 80` entries, approximately 44 MiB at eight bytes per entry.
- No quadratic-in-bootstrap-draw memory allocation was identified.
- The synthetic 20,000-draw check completed with approximately 116 MiB peak process RSS in this environment.
- No Python 3.11-only API was identified. `zip(strict=True)` is supported in Python 3.10.
- The existing cluster worker's `--stage run` invocation is compatible with the v2.2 runner.
- Thread limits and inherited HiGHS single-thread configuration are preserved.

Actual node walltimes, shared-filesystem locking behavior and the 7,200-second worker timeout remain unverified on `node001–node006`.

---

## 6. Cross-track compatibility

### Development summary and frozen predictor

**Schema compatibility — PASS. Authorization integrity — P0-01.**

I exercised a synthetic round-trip through the actual development predictor exporter, JSON serialization, confirmation verifier, predictor loader and zero-shot prediction functions.

| Required field | Development output | Confirmation consumer |
|---|---|---|
| `config.protocol_version` | `"2.2"` | Accepted |
| `v2_2_promotion_scorecard.all_passed` | Boolean | Accepted |
| `v2_2_promotion_scorecard.primary_arm` | `focused_G_C_sqrt` | Accepted |
| `feature_names` | Four registered features | Accepted |
| `means`, `stds`, `coef` | Matching vectors | Accepted |
| `intercept` | Finite scalar | Accepted |
| `threshold` | 0.5 | Accepted |
| Replay-zero features | Present | Applied |
| Labels from replay 1 onward | Present | Applied |
| Confirmation refitting | None | `refit=False` |

All three budget-specific predictions completed without `KeyError` or schema-related `PermissionError`.

The model feature names match exactly across tracks.

### CLI compatibility

`scripts/run_sealed_confirmation.py:55–100,817–843,861–917`

| Argument | Assessment |
|---|---|
| `--dry-run-dev` | Safe default |
| `--execute-sealed` | Explicit opt-in required by CLI |
| `--v22-summary` | Correctly forwarded |
| `--frozen-predictor` | Correctly forwarded |
| `--dry-run-summary` | Recognized and consumed |
| `--dry-run-opf-case` | Development only |
| `--use-kf49-fixture` | Rejected in sealed mode |
| `--smoke` | Rejected in sealed mode |
| `--stage prepare/shard/reduce` | Compatible |
| `--num-shards`, `--shard-index` | Validated |
| `--infrastructure-retry` | Recorded, with the P0-02 limitation |

If `--dry-run-summary` is omitted, the runner searches for `confirmation_summary.json` beside the supplied v2.2 summary.

A genuine `all_passed=True` development summary is insufficient by itself for live CLI execution. A matching successful rehearsal is also required.

### IEEE-300 static assessment

`GeneralOPFTask` correctly derives its demand dimension dynamically. `_grid` maps external MATPOWER bus identifiers into internal array indices, so nonconsecutive bus numbers are supported.

`omc_halfspaces()` preserves both signed AGC trigger groups and removes impossible zero-slope triggers. Aggregate ramp triggers and corrective thermal coverage are retained.

The outstanding concerns are P1-05 and P1-06. Actual IEEE-300 feasibility cannot be certified from the source alone.

### KF49 CSV assessment

The implemented reader is named `_sealed_returns`, rather than `_value_weighted_sealed`.

I exercised it exclusively against synthetic compressed CSV streams constructed in memory.

| Synthetic condition | Observed behavior |
|---|---|
| Compact `20180101` and `20251231` dates | Accepted |
| Exact final requested date | Stops immediately |
| First later date | Stops before parsing its returns |
| CRLF blank line before equal-weighted block | Stops cleanly |
| Equal-weighted observations after normal separator | Zero included |
| Unexpected nonblank section heading | Raises `PermissionError` |
| LF-only preceding records | Raises `PermissionError` |
| Premature EOF after 55 valid rows | Accepted, see P2-01 |

The parser handles the expected value-weighted block boundary correctly under its assumed layout. The actual sealed CSV layout was not inspected.

---

## 7. P2 — Minor findings

| ID | Location | Finding and minimal fix |
|---|---|---|
| P2-01 | `ArchiveSubspaceIS/src/archive_subspace_is/benchmarks/confirmation_domains.py:316–357` | CSV validation assumes fixed-width preceding rows and CRLF. It also accepts incomplete coverage once more than 49 complete rows exist. Add synthetic compressed-stream tests for block identity, chronological ordering, premature termination and expected coverage. |
| P2-02 | `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:1212–1228,1283–1290` | Development policy-bank sensitivity reports pairwise regret contrasts only. The shared minimum cancels, leaving sensitivity of the random MC margin unreported. Recompute both signed TOST contrasts for each common deletion, retaining the registered main test. |
| P2-03 | `ArchiveSubspaceIS/workflow/02_plan/protocol_manifest_v2_2.json:135–142` and `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:1045–1046,1620` | The upper percentile convention is implemented as `higher` and disclosed in results. R3 line 109 requests prospective registration in the manifest. Record the convention explicitly and update the pinned digest. |
| P2-04 | `ArchiveSubspaceIS/scripts/run_phase2_v22_study.py:526–571,597–599,1803–1821` | Prepared oracle `Z` arrays alone total 4,461,120,000 bytes. Rehashing all banks on 96 workers entails at least 428 GB of aggregate logical reads. Queued workers can also repeat completed reductions. Use validated shared provenance and idempotent reduction while retaining integrity checks. |

---

## 8. Isolation and preservation

| Protected component | Result |
|---|---|
| `MetaPrior_FourPillars/` | **PASS** |
| `run_phase1_dev_study.py` | **PASS** |
| `run_phase2_dev_study.py` | **PASS** |
| Frozen protocol manifests | **PASS — unchanged** |
| R3 amendment | **PASS — unchanged** |
| Audit filesystem modifications | **Zero** |
| IEEE-300 opened during audit | **Zero** |
| Real KF49 ZIP opened during audit | **Zero** |

Verified Git tree and blob identities:

```text
MetaPrior_FourPillars/
4c433236fa766b60d63370aa56afa02a8ca8219b

ArchiveSubspaceIS/scripts/run_phase1_dev_study.py
a1519b825ce8bed468e1679b431cddf5d6546942

ArchiveSubspaceIS/scripts/run_phase2_dev_study.py
5ac48298bd49d6c604ebf8483718973321e59c21
```

The protected tree matches the requested SHA exactly. Both historical runners match their executed historical revisions and current working-tree contents.

Git evidence establishes preservation of tracked contents. It cannot independently establish historical file-open activity by previous processes. I can certify zero sealed-asset access during this audit.

## 9. Final release decision

The estimator geometry, primary-only promotion mechanism, matched comparators, statistical calculations and 96-way replay partition are in good condition.

The development G2 boundary and provenance findings should be corrected before consuming the fresh prospective development experiment. Confirmation must remain locked pending resolution of the release authorization, one-shot reservation and literal gap-custody requirements.

```text
P0_COUNT: 3
P1_COUNT: 7
VERDICT: NEEDS_FIX
```