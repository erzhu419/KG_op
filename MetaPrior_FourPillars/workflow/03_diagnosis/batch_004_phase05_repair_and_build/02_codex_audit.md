VERDICT: FAIL (P0=8, P1=8, P2=4)

**Do not launch confirmation blocks 32–63 on the current implementation.**

The leading skew correction is mathematically sound, the principal comparator implementations are correct, and the computational cost is manageable. However, I independently reproduced silent Phase-0 output drift, an incomplete falsification grid, insufficient experimental coupling, and a materiality gate that can declare success when the designated four-state challenger loses.

I audited the working tree against `86ac8af7d8a44f329d16e57df1a52f92e982a039`, including all 10 modified and 11 untracked files. I performed two complete in-memory Phase-0 comparisons and two full Phase-0.5 development-block timings.

**No files were edited. No confirmation observations were generated. No cluster jobs were submitted.**

## 1. Previous-issue closure

The detailed contract comes from `Paper4_Phase0_Ruling.md` and its accepted translation in `batch_003_phase0_32block_empirical_results/04_triage_decision.md:49–68`.

| Requirement | Status | Finding |
|---|---|---|
| P0-01 Record amendments | RESOLVED | Corrected win counts, contrasts, oracle losses and harm-margin interpretation independently verified. |
| P0-02 Development preservation | PARTIAL | RNG and predictive losses preserved. Exactly 112 curvature fields changed under the unchanged V2 fingerprint. |
| P0-03 Symmetric skewness | PARTIAL | Core mathematics and scheduled prediction paths pass. Zero-data clipping and intercept decomposition need attention. |
| P0-04 Covariance repair | PARTIAL | Both repaired covariance matrices are correct. The ladder confounds covariance shape with calibration. |
| P0-05 Conserved prior mass | PARTIAL | Exact parent-mass conservation passes. Effective duplicate-prior accounting fails. |
| P0-06 Killer controls | PARTIAL | Implementations pass. Mandatory unconditional pooling is absent from experiment B. |
| P0-07 Allocation and multipair | PARTIAL | Correct invariant algebra and Walsh projection. Incomplete grid and common-random-number coupling. |
| P0-08 Provenance | PARTIAL | Package digest and overlap rejection work. Producer fingerprint and historical solver reconciliation are incomplete. |
| P0-09 Confirmation gate | PARTIAL | Correct paired Student inference and Holm calculations. Incorrect overall method-selection rule. |

All source paths below are relative to `src/metaprior_var/` unless otherwise specified.

---

## 2. P0 — Blocking findings

### P0-1. Silent Phase-0 output drift under an unchanged fingerprint

**Files:** `transfer.py:70–94`, `benchmarks.py:175–181`, `shards.py:28,142–145`

The original implementation used:

```python
max_curvature=float(curvature.max(initial=0))
```

The working tree uses:

```python
max_curvature = float(curvature.max()) if curvature.size else 0.0
```

The new calculation is mathematically preferable. It also changes existing Phase-0 shard contents because both studies share `SequentialResult.diagnostics()`.

I loaded the complete `86ac8af7` package directly from Git into an independent in-memory Python namespace and replayed development block 0 under both implementations.

| Experiment | Rows | Changed numerical fields | Other differences |
|---|---:|---:|---:|
| `sign_reversal` | 24 | 48 | 0 |
| `partial_transfer` | 16 | 32 | 0 |
| `allocation_sqrt2b` | 85 | 0 | 0 |
| `spectral_and_contamination` | 18 | 32 | 0 |
| **Total** | **143** | **112** | **0** |

Examples of exact changes:

| Field | HEAD | Working tree |
|---|---:|---:|
| Reversal `Protected.max_curvature` | 0 | −0.120429285155654 |
| Partial `Protected.max_curvature` | 0 | −0.010775061571799 |
| Contamination `GlobalProtected.max_curvature` | 0 | −0.017415411651528 |

All eight V2 configuration fingerprints matched. Both validators accepted each other's shards. Restoring just these curvature fields to zero in memory produced **byte-identical serialized rows for all 143 cells**.

`summary.py:70–115,201–204,224–267` also intentionally changes the V2 summary and report.

**Minimal fix:** Preserve the historical V2 serialization of curvature, for example by explicitly requesting legacy diagnostics from `benchmarks._evaluate`. Keep the exact negative maximum for Phase-0.5. Publish amended development reports separately from preserved historical reports.

Add a regression test that compares canonical V2 outputs with frozen reference hashes.

#### Why `benchmarks.py` changed

The actual Git diff is `+34/−20`, totaling 54 touched lines.

- `benchmarks.py:240–245` extracts `_partial_tasks`.
- `benchmarks.py:363–384` extracts `_contamination_tasks`.
- `benchmarks.py:252,404` replaces the original inline generators with those helpers.

The extracted code preserves draw order, corruption ordering, sign generation, dimensions, and final archive shuffle.

**The `benchmarks.py` refactor itself passed. The drift originates in `transfer.py`.**

---

### P0-2. Incomplete producer fingerprint and execution-source coverage

**Files:** `shards.py:37–63`, `phase05.py:388–416,481–484,517–539`, `scripts/run_phase05_study.py:8–14,30–44`

The package SHA-256 implementation correctly hashes all 12 current top-level package Python files, including:

- `phase05.py`
- `phase05_summary.py`
- `baselines.py`
- `likelihood.py`
- `transfer.py`
- `benchmarks.py`
- `archive.py`

Current digest:

```text
c34f84ad9effb791cdf7dad9157cc0f905202eed02d7d2bc66b254b86c350d3c
```

However, `source_digest()` excludes both execution scripts. Those scripts determine threading, package selection, experiment dispatch, publication and summarization behavior.

More importantly, the accepted contract at `04_triage_decision.md:55` requires producer metadata in `config_fingerprint`. The implementation includes only `source_digest` alongside the schema and experiment configuration.

I repacked a second development smoke block with altered producer metadata, including `numpy_version="0"` and `git_commit="unknown"`.

```text
same config_fingerprint = True
accepted producer records = 2
```

The summarizer accepted both.

The current producer also reports:

```text
git_commit = 86ac8af7d8a44f329d16e57df1a52f92e982a039
git_dirty = True
```

All six new executable and test files remain untracked. A checkout of the current commit alone cannot reproduce this build.

**Minimal fix:**

1. Hash the package and both Phase-0.5 scripts using canonical relative paths.
2. Include commit, dirty status, solver version and Python/NumPy/SciPy versions in a canonical producer fingerprint.
3. Require a single frozen producer configuration across confirmation shards.
4. For Git-free cluster deployments, distribute the frozen producer manifest with the source and verify its digest.
5. Freeze the reviewed implementation in Git before deployment.

The existing stale-digest and duplicate-block checks should remain.

---

### P0-3. Historical solver agreement remains incompletely reconciled

**Files:** `tests/test_phase05.py:328–358`, `baselines.py:74–144`, `workflow/03_diagnosis/batch_003_phase0_32block_empirical_results/01_handoff.md:3–6`

The ruling explicitly requires agreement over cases predating the solver patch.

The new regression test checks ten synthetic lognormal datasets against a restarted L-BFGS-B optimization. This is a useful mathematical regression test. It does not identify or reconcile the historical cluster shards produced before commit `54893e36`.

I separately compared the historical `be783e36` implementation with the current solver on the 56 applicable development-block-0 datasets, under both slope penalties.

| Solver | Cases | Maximum prediction difference |
|---|---:|---:|
| `Signed2SlopeGamma` | 56 | \(8.57\times10^{-12}\) |
| `Signed2SlopeGammaReg` | 56 | \(4.34\times10^{-12}\) |

**112/112 comparisons passed \(10^{-8}\).**

I also checked the existing pre-patch local block-0 shard collection. Maximum MSE difference was \(7.94\times10^{-12}\), and all 96 slope-control menu-regret comparisons were identical.

The historical 128 individual cluster shards and their producer mapping were unavailable in this workspace. The archived aggregate summary cannot establish complete agreement.

**Minimal fix:** Produce a retrospective manifest of historical producer versions and replay the two slope controls on the applicable pre-patch cases. Record maximum prediction deviations, changed decisions, solver failures and any unresolved producer assignments. Preserve the original shards.

---

### P0-4. The covariance ablation ladder is confounded

**Files:** `phase05.py:38–46,151–165`, `phase05_summary.py:54–63,263–265`, `README.md:236–238`

The coder's caveat is correct. The current ladder is:

| Method | Energy | Structure shape | Direction state |
|---|---|---|---|
| `Legacy3_Raw` | Normalized | Full | Fixed |
| `Legacy3_Skew` | Normalized | Full | Fixed |
| `FullQ_3State_Skew` | Repaired | Full | Fixed |
| `DiagQ_3State_Cal_Skew` | Repaired | Diagonal | Calibrated |
| `DiagQ_4State_Skew` | Repaired | Diagonal | Fixed + calibrated |

The third-to-fourth transition changes two factors simultaneously. Consequently, the measured difference cannot identify the contribution of discarding off-diagonal covariance.

This violates the prespecified contrasts in `Paper4_Phase0_Ruling.md:290`.

**Minimal fix:** Add `DiagQ_3State_Fixed_Skew`.

```python
diag_fixed = BlockwiseGammaTransfer(
    src, structure_mode="diag_Q"
)

pred["DiagQ_3State_Fixed_Skew"] = (
    diag_fixed.predict_eb(*args, skew_correct=True).mean
)
```

The resulting adjacent comparisons isolate:

1. Skew correction.
2. Energy normalization removal.
3. Full versus diagonal covariance.
4. Fixed versus calibrated borrowing.
5. Three versus four states.

Include these paired contrasts explicitly in `phase05_summary._paired`, both B and C schemas, documentation and tests.

Adding `FullQ_3State_Cal_Skew` would also provide a valid bridge. Adding both would enable a complete shape-by-calibration interaction analysis.

---

### P0-5. Experiment B omits half the required feasible archive allocations

**Files:** `phase05.py:31–32,62–65`, `tests/test_phase05_study.py:25`, `README.md:200–204`

The frozen ruling at lines 253–256 and accepted triage at line 66 require \(B\in\{64,128\}\) and \(r_s\in\{2,4,8,16,32\}\), where feasible.

| Budget | Required \(r_s\) | Implemented | Missing |
|---:|---|---|---|
| 64 | 2, 4, 8, 16, 32 | 4, 8 | **2, 16, 32** |
| 128 | 2, 4, 8, 16, 32 | 4, 8, 16 | **2, 32** |

The test currently freezes the incomplete grid at 20 cells.

I exercised **all 20 missing cells** in memory using development block 0, both amplitudes and both target budgets.

```text
20 [(64, 2), (64, 16), (64, 32), (128, 2), (128, 32)]
22 methods per cell
6.929612 seconds
```

All completed successfully. There is no demonstrated feasibility restriction preventing their inclusion.

**Minimal fix:**

```python
ARCHIVE_BUDGETS = tuple(
    (B, B // r, r)
    for B in (64, 128)
    for r in (2, 4, 8, 16, 32)
)
```

This increases experiment B from 20 to 40 cells and the total from 84 to **104 cells per block**. The original \(16\times4\) design remains included exactly once.

Also freeze the strong-arm definition and high-recall threshold before collecting results, as required at ruling line 255. The current code records recall but contains no such declaration.

---

### P0-6. Incomplete common-random-number coupling

**Files:** `phase05.py:107–125,230–252,456–465`, `README.md:202–209`

Experiment A derives its latent stream from:

```python
key = B, AMPLITUDES.index(b), SCALES.index(scale)
```

Thus support, source signs and paid target are shared across replication counts within a fixed `(B,b,scale)` group. They change across budgets and scale regimes.

Both experiments independently reseed archive observations by allocation:

```python
_streams(block, 1, *key, n, r)
_streams(block, 2, B, ns, rs)
```

Experiment B correctly shares latent support, task signs, target signs, target designs, indexed target noise and menu. Its archive noise remains independently generated across allocation alternatives.

The ruling at line 254 requires common indexed noise arrays across budget variants.

This discrepancy increases paired Monte Carlo noise and weakens attribution of differences to the allocation and nuisance-scale intervention.

**Minimal fix:**

- Generate support and latent signs once per block for each experiment.
- Generate common indexed source-design and standard-normal noise arrays with dimensions sufficient for the largest declared \(n_s,r_s\).
- Construct each allocation by slicing the corresponding site and replication indices.
- Derive amplitude and scale variants deterministically from those shared latent draws.
- Keep evaluation menus and truth streams separate.
- Update `_sharing_keys` and add coupling tests that inspect underlying random draws, beyond hash equality.

Preserve iid sampling within each individual design.

---

### P0-7. Mandatory unconditional-pooling control missing from experiment B

**Files:** `phase05.py:38–49,172–176,277–283`

`UnconditionalPool_Skew` appears only in `METHODS_C` and `_confirmation_row`.

Experiment B's hard partial-transfer benchmark therefore omits a comparator explicitly required by ruling line 256.

Direct verification:

```text
"UnconditionalPool_Skew" in METHODS_B = False
```

The implementation already exists and is mathematically compatible with the multipair Walsh evaluator. An independent complete-cube projection check including this additional control passed.

**Minimal fix:** Move `UnconditionalPool_Skew` into `_COMMON` and its calculation into `_predict`. Remove its separate C-only calculation.

Also explicitly include the existing weakly regularized `Signed2SlopeGamma` if the ruling's raw slope control is intended to be distinct from `Signed2SlopeGammaReg`. The current shared method list contains only the latter frequentist variant.

---

### P0-8. The materiality gate can approve a failed primary challenger

**Files:** `phase05_summary.py:17–23,125–161`, `tests/test_phase05_study.py:179–209`

The ruling designates four states as the full challenger at line 222 and requires a single final method at line 292.

The implemented decision is:

```python
gate["passed"] = any(gate["candidates"].values())
```

The three candidates include the nested three-state ablation and protected sequential predictor.

I constructed a synthetic 32-block, 24-cell confirmation panel with every control at regret 0.50.

| Candidate | Regret | Gate result |
|---|---:|---|
| `DiagQ_4State_Skew` | 0.60 | FAIL |
| `DiagQ_3State_Cal_Skew` | 0.40 | PASS |
| `Protected_4State_Skew` | 0.60 | FAIL |
| **Overall gate** | | **PASS** |

This is a concrete false approval of the designated four-state procedure.

There is a second multiplicity consequence. The implementation applies Holm to 21 superiority comparisons. The five adverse groups per candidate use ordinary pointwise UCBs. Selecting any passing candidate introduces an additional choice across those safety tests.

**Minimal fix:**

```python
PRIMARY = "DiagQ_4State_Skew"

if eligible:
    gate["passed"] = gate["candidates"][PRIMARY]
```

Retain the other candidate results as prespecified diagnostics. Retaining the existing 21-test Holm adjustment is conservative for the fixed primary method.

If the scientific objective is formally changed to selecting among three procedures, predeclare and adjust the complete composite candidate tests, including adverse-regime requirements, before collecting evidence.

Update the tests to explicitly reject the synthetic counterexample above.

---

## 3. P1 — Recommended corrections

### P1-1. Duplicate priors are not effectively merged

**Files:** `transfer.py:79–93,188–190,227–259,270–283`, `phase05.py:367–373,444–450`

The original four-state mass splitting is exact. Empty blocks alias their three transfer-state kernels to cold, but the corresponding probabilities, reported marginals and sequential penalties remain separate.

With both blocks empty, I obtained:

```text
q =
[[0.625   0.1875  0.09375 0.09375]
 [0.625   0.1875  0.09375 0.09375]]

penalty_min = 10.243406803946096
```

For the effective single cold prior, the appropriate marginal is `[1,0,0,0]` and the penalty is zero.

EB predictions are equivalent after summing identical experts. The reported state interpretation and sequential bound are incorrect for this case.

**Fix:** Canonicalize effective states after archive fitting, sum aliased prior probabilities, and use those masses for state diagnostics and sequential penalties. Preserve historical V2 behavior separately.

### P1-2. A nonempty zero-direction block incorrectly receives full cold covariance

**Files:** `transfer.py:191–201`, `tests/test_phase05.py:193–196`

The calibrated state switches to cold whenever:

```python
float(src.coef @ src.coef) == 0.0
```

I constructed a valid symmetric two-task archive with:

```text
retained main indices = [[0]]
coefficient = [0.]
trace(Q) = 0.06229153167434352
```

The calibrated/cold kernel diagonal was 5.0.

Under ruling line 228, the correct diagonal is:

\[
4+0.5+0.05(0.5)=4.525.
\]

A zero direction in a retained block still has the prescribed cold residual.

**Fix:** For every nonempty calibrated block, use `direction + self.eps*K`. Reserve full cold fallback for an empty block. Correct the test that currently enforces this discrepancy.

### P1-3. Zero-observation protected predictions clip the prior

**Files:** `transfer.py:134–139,268–283`, `tests/test_phase05.py:116–136`

The zero-observation branch averages individually clipped expert prior predictions.

Using the existing test fixture with \(L=0.4\):

| Predictor | Weighted prior | Returned prediction |
|---|---:|---:|
| Four-state protected | 0.0646875 | 0.03359375 |
| Global calibrated protected | 0.1725 | 0.0500000 |

Both prior mixtures lie inside the declared interval.

The existing test uses \(L=4\), which does not expose this behavior.

**Fix:** Return the exact weighted prior when `n == 0`. Preserve the existing per-expert clipping for observed sequential prefixes. Add a narrow-width regression fixture.

### P1-4. `intercept_only` measures empirical panel level

**Files:** `likelihood.py:159–162`, `phase05.py:169–171`, `README.md:217–219`

The decomposition uses `np.mean(delta)` across all supplied prediction sites, including evaluation sites and the decision menu.

For an explicit intercept prior of variance four, its conditional contribution is instead

\[
\delta_\alpha
=2\mathbf 1^\top[v-w\odot(\Sigma v)].
\]

Using the same fitted model and prediction point:

| Prediction context | Reported intercept shift |
|---|---:|
| Point alone | 0.237308664 |
| Four-point test panel | 0.244691676 |
| Complete sign cube | 0.248383117 |

The full correction is unaffected. The partial ablations depend on unrelated prediction sites.

**Fix:** Use the explicit intercept covariance component for lattice fits and define centered correction as its complement. Alternatively, retain the current decomposition under an explicit empirical-panel-level label and limit the associated claim.

### P1-5. MAP tie resolution can violate scale invariance numerically

**Files:** `theory.py:179–182,203–207`

This valid input produces different MAP indices after scaling all variances by 0.1:

```python
X = np.array([
    [-1, -1, -1],
    [ 1, -1,  1],
    [ 1, -1, -1],
    [ 1, -1,  1],
])
S2 = np.array([5, 4, 5, 3])
```

At `r=4, b=.4, tau=0`:

```text
scale 1.0 → (0, 1)
scale 0.1 → (0, 2)
```

The exact likelihood contains a tie. Floating-point normalization introduces a tiny ordering difference that `np.argmax` resolves differently.

**Fix:** Apply deterministic lexicographic tie resolution within a documented floating-point error tolerance. Preserve ordinary score ordering outside that tolerance.

### P1-6. Smoke execution can consume reserved confirmation draws

**Files:** `scripts/run_phase05_study.py:20–28`, `phase05.py:55–56,290–334`

The CLI currently permits:

```text
--smoke --block-start 32
```

Smoke cells use the actual full-study streams. Such an invocation would expose confirmation observations before confirmation.

The full runner also accepts development IDs. The summarizer correctly withholds a decision unless the C block IDs are exactly 32–63.

**Fix:** Reject smoke runs intersecting 32–63 or assign smoke a separate seed namespace. Require the confirmation range for production C runs, with an explicitly labeled development mode for historical replays.

### P1-7. Adverse-regime averaging can conceal concentrated harm

**Files:** `phase05_summary.py:117–122,144–155`, `README.md:230–235`

Each corruption type averages its three positive rates.

I constructed a synthetic panel where all controls incur 0.50, all challengers incur 0.40, and every fully contaminated cell incurs 0.65.

```text
Fully contaminated harm        +0.150000
Grouped corruption UCB95       −0.016667
Overall gate                    PASS
```

The calculation matches the README's declared grouping. Its safety interpretation is restricted to that grouped estimand.

**Fix:** Explicitly restrict the adverse claim to the averaged corruption distribution, or add prespecified rate-specific vetoes, particularly at \(\rho=1\).

### P1-8. Spectral correction and matched negative controls remain unimplemented

**Files:** `benchmarks.py:314–337`, `baselines.py:187–198`, `phase05.py:27–49`

The new kernel helper supports singular spectral priors. There is no Phase-0.5 spectral experiment exercising that capability.

Ruling lines 131 and 155 request corrected spectral fits, matched random rotations, equal-rank linear fits and appropriate negative controls.

**Fix:** Add a separate V3 spectral diagnostic with matched rotations, the zero predictor and corrected eligible Gamma fits. Keep it outside the primary confirmation gate and leave the original V2 spectral experiment preserved.

---

## 4. P2 — Minor findings

| ID | Location | Evidence and minimal fix |
|---|---|---|
| P2-1 | `likelihood.py:148,266–267` | An empty jointly estimated unknown-mean fit sets `f_mode=0` while `_mean_direction` remains `None`. `predict_skew` consequently returns the prior instead of raising `NotImplementedError`. Guard `f_mode is not None` as well. |
| P2-2 | `theory.py:179–193` | At extreme amplitudes, calculating \(p^\top v\) can round to exactly ±1 and erase a small positive minority mass. Compute separate positive/negative log masses or direct `logsumexp(log(S2)-σ*b*v) - logsumexp(log(S2))` in this regime. |
| P2-3 | `phase05_summary.py:36–43,136–142` | A synthetic constant regret of `.475` versus `.500` produces `−.02500000000000019`, Holm \(p=0\), and passes the strict threshold at nominal equality. Add a machine-precision boundary guard and zero-SE regression test. |
| P2-4 | `workflow/03_diagnosis/batch_004_phase05_repair_and_build/01_codex_build_report.md:24` | The report says Holm applies across the primary contrasts and adverse checks. Code adjusts 21 primary tests and separately checks 15 pointwise adverse bounds. Correct the report to match the actual calculation. |

For P2-2, the explicit adversarial case used \(b=30,r=4,\tau=0\), `X=vstack([ones(3),1-2*eye(3)])`, and `S2=[1,1e-18,2e-20,3e-22]`.

```text
Implementation   [179.30685, 179.30685, 179.30685]
Direct logsumexp [ 67.86723,  67.98424,  91.36885]
```

The frozen amplitudes `.25` and `.40` passed this same numerical check to \(4.45\times10^{-16}\).

---

## 5. Mathematical and statistical checks that passed

### 5.1 Leading Laplace skew correction

**Files:** `likelihood.py:144–163,190–213,326–347`

The implemented formula is correct.

Writing \(W=\operatorname{diag}(w)\),

\[
\Sigma=K-KW^{1/2}
(I+W^{1/2}KW^{1/2})^{-1}W^{1/2}K,
\]

and using

\[
K^{-1}\Sigma=I-W\Sigma,
\]

gives the required dual expression

\[
\delta_*=
\frac12K_{*X}\left[v-w\odot(\Sigma v)\right],
\qquad
v=w\odot\operatorname{diag}\Sigma .
\]

The actual implementation reconstructs \(w\) from `_sqrt_w**2`, creates a separate prediction vector and returns the original predictive variance.

For a rank-one factor with posterior coefficient variance \(V_\beta\), the correction reduces to

\[
\delta_\beta=\frac12V_\beta^2\sum_i w_i\phi_i^3,
\]

which the factor regression tests independently verify.

Additional numerical checks:

| Check | Result |
|---|---:|
| Three-dimensional Bayesian slope primal versus dual correction | \(9.71\times10^{-16}\) |
| 45³ versus 65³ adaptive quadrature | \(3.86\times10^{-13}\) |
| Raw posterior prediction norm error | 0.308340 |
| Corrected posterior prediction norm error | 0.001061 |
| SKIMFA dense versus implemented skew | \(5.00\times10^{-16}\) |
| DSP dense versus implemented skew | \(1.83\times10^{-15}\) |
| SKIMFA/DSP fitted hyperparameters | Bit-identical |
| Proposition 1 uncorrected limit | −0.171831320442 |
| Proposition 1 corrected limit | +0.002134019225 |

The well-conditioned dense tests, singular factor tests, near-collinear quadrature tests, evidence equality and mask-weight equality passed.

The correction is a leading approximation. These results do not establish universal improvement over every posterior or dataset.

### 5.2 Symmetric comparator treatment

| Comparator | Implementation | Verdict |
|---|---|---|
| `TargetOnlyOAK_Skew` | `baselines.py:249–275` | PASS |
| `GlobalWarmCold_Skew` | `baselines.py:282–293` | PASS |
| `GlobalCalibrated_Skew` | `baselines.py:296–300` | PASS, subject to zero-direction edge |
| `GlobalCalibrated2_Skew` | `baselines.py:303–305` | PASS, same edge |
| `UnconditionalPool_Skew` | `baselines.py:278–279` | PASS implementation, missing B |
| `SKIMFA_Gamma_Skew` | `baselines.py:353–365,368–404` | PASS |
| `DSP_Het_Gamma_Skew` | `baselines.py:353–365,407–433` | PASS |
| `ScreenedPerPairGammaRidge_Skew` | `baselines.py:231–236` | PASS |
| `DiagRE_Gamma_Skew` | `baselines.py:239–246` | PASS |
| `Bayesian2SlopeGamma_Skew` | `baselines.py:201–228` | PASS |
| `BlockOracle_DiagQ_Skew` | `phase05.py:284–286` | PASS |
| `OracleSupport_Gamma_Skew` | `phase05.py:264–266` | PASS |
| Both decoded Gamma corrections | `phase05.py:132–137` | PASS |

`transfer.py:245–254` takes evidence from the original fitted mode before calculating the corrected conditional forecast. The posterior probabilities depend exclusively on original evidence and prior mass.

`archive.py` is unchanged. The archived coefficient arrays and source EM calculations receive no skew-corrected target predictions.

### 5.3 Protected sequential predictability

**Files:** `transfer.py:105–139,261–283`

For prefix \(i\), each expert fits:

```python
fit_gamma_laplace(y[:i], reps[:i], mu[:i], K[:i, :i])
```

The cross-covariance contains only columns before \(i\). Both current and fresh-site predictions use `predict_skew` before clipping.

The sequential probabilities use cumulative losses through \(i-1\):

```python
prefix[1:] = np.cumsum(losses[:-1], axis=0)
```

I perturbed every suffix of the target response array and checked that current forecasts and weights through the perturbation point remained unchanged for both protected variants.

**PASS.** Independent dense prefix calculations agreed within approximately \(2.5\times10^{-12}\).

Nonempty maximum curvatures were genuinely negative. On one fixture they were `−0.01385389` and `−0.01695384`.

The zero-observation exception is P1-3.

### 5.4 Covariance energy and prior conservation

**Files:** `transfer.py:18–36,183–214`

For nondegenerate retained blocks, both repaired structures implement the required formulas:

\[
K_{\mathrm{full}}
=(1-\epsilon)\Phi(V+\mu\mu^\top)\Phi^\top+\epsilon K_0,
\]

\[
K_{\mathrm{diag}}
=(1-\epsilon)\Phi\operatorname{diag}
(\operatorname{diag}V+\mu^2)\Phi^\top+\epsilon K_0.
\]

The multiplier \(0.5/\operatorname{tr}Q\) occurs exclusively in the `legacy_norm` branch.

The four-state probability split is exact.

| Parent type | Child mass | Number of children per parent |
|---|---:|---:|
| Cold–cold | 1/2 | 1 |
| Other mask with no signed coordinate | 1/16 | 1 |
| One signed coordinate | 1/32 | 2 |
| Two signed coordinates | 1/64 | 4 |

All nine original parent probabilities are recovered exactly, and `PRIOR_4.sum()` equals 1.

The duplicate-prior and zero-direction exceptions are P1-1 and P1-2.

### 5.5 Killer-control fairness

I found no double regularization in the principal implementations.

- **Bayesian slopes** use exactly \(K=4+u_Mu_M^\top+u_Iu_I^\top\), with zero cold residual. The singular dual solver is used directly.
- **Screened ridge** uses \(\Phi/\sqrt p\), where \(p\) is the selected feature count. This corresponds to coefficient variance \(1/p\), matching historical `BasisGammaRidge` at `benchmarks.py:155–160`.
- **Diagonal random effects** use exactly \(\operatorname{diag}V+\mu^2\) as coefficient variances.
- **Global calibration** uses the required probability vectors \((.5,.25,.25)\) and \((.5,.5)\).
- **Decoded log ridge** uses precision weighting. For Walsh factors, common replication and unit prior variance, it reduces exactly to
  \[
  \hat\beta=\frac{\sum_i\phi_i Z_i}{N+\psi_1(a)}.
  \]
- **Fixed zero** returns zero identically and achieves RMSE \(b\) in experiment A.
- **Oracle support** receives unsigned true feature columns without target signs or amplitudes. Its unit coefficient variance differs from the screened ridge's \(1/p\). Document this prior difference when interpreting the oracle diagnostic.

### 5.6 Scale-invariant likelihood and information

**Files:** `theory.py:139–207`

For binary Walsh features,

\[
\sum_i p_i e^{-\sigma bv_i}
=\cosh b-\sigma\sinh b\,p^\top v.
\]

The implemented sign-specific score is consequently correct:

\[
\log L_v(\sigma)
=-a\sigma b\sum_i v_i
-T\log(\cosh b-\sigma\sinh b\,p^\top v).
\]

The latent sign is marginalized once per source task.

The normalization `s/s.max()` followed by normalization to unit sum prevents overflow from summing large finite variances.

| \(B=128\) | \(r=8\) | \(r=16\) |
|---|---:|---:|
| Known-scale coefficient | 2940 | **3150** |
| Invariant coefficient | **2436.999754** | 2334.379958 |

The weak-signal preference reversal is reproduced.

Mixed zeros, very large finite scales, very small finite scales and single-site tasks passed the normal-range tests. All-zero tasks contribute zero information by convention. The MAP tie and extreme-amplitude exceptions are documented above.

### 5.7 Multipair rank-one diagnostic

**Files:** `phase05.py:204–227,230–274`

The implementation correctly reconstructs pre-clipping Walsh coefficients using

\[
\frac{(z^\top x)^2-d}{2}
=\sum_{j<k}z_jz_kx_jx_k.
\]

The least-squares basis includes the intercept, every main effect, explicit pair coordinates and cold pair-kernel sections. The reported loss extracts the three true interaction coefficients.

This eliminates empirical intercept and main-effect contamination.

An independent complete \(2^9\)-point sign-cube evaluation agreed with the reconstruction to \(8.33\times10^{-17}\), including the additional unconditional-pooling comparator.

For \(q=3,b=.25\):

\[
\text{zero pair loss}=3b^2=.1875,\qquad
\text{rank-one floor}=2b^2=.125.
\]

**PASS.** The floor concerns expectation over target signs. A realized block can fall below it.

One interpretation distinction is important. The implemented metric scores the active three-dimensional pair subspace. The ruling's full-basis equality also accounts for off-support pair energy. The stated lower bound remains valid for the active-subspace projection.

### 5.8 Fresh blocks, leakage and fitted-mean sharing

**Files:** `benchmarks.py:63–66,340–360`, `phase05.py:147–181,188–201,290–340`

I compared initial RNG states without sampling confirmation observations.

```text
Phase-0 development stream states    17,280
Fresh C stream states                 3,200
Intersection                              0
```

The original Phase-0 seed namespace and actual block indices are preserved for C. The designated confirmation range is disjoint from development blocks.

The estimator inputs contain paid target contrasts, frozen archive and prediction sites. True surfaces enter scoring after prediction. Changing the evaluation truth and oracle mask left deployable predictions unchanged in the existing regression test.

The common full-dimensional mean is fitted once and reused across all variance predictors. Oracle and known-support means are separately labeled.

**PASS for the intended fresh invocation.** The CLI reservation weakness remains P1-6.

### 5.9 Paired inference and Holm arithmetic

**Files:** `phase05_summary.py:27–51,125–162`, `summary.py:22–31`

The implementation correctly computes

\[
D_j=\frac1{24}\sum_{c=1}^{24}
(L_{j,c,\mathrm{candidate}}-L_{j,c,\mathrm{control}}),
\]

followed by

\[
\mathrm{UCB}_{95}
=\bar D+t_{.95,31}\frac{s_D}{\sqrt{32}}.
\]

The left-tail materiality test has the correct sign:

\[
p=F_{t_{31}}\left(
\frac{\bar D+.025}{s_D/\sqrt{32}}
\right).
\]

The strict primary condition is `ucb95 < -DELTA_OP`. The adverse condition is `ucb95 <= ADVERSE_TOL`.

The Holm step-down adjustment correctly sorts p-values, multiplies by decreasing family sizes, applies the cumulative maximum and restores original order.

The synthetic Holm fixture produced:

```text
Input     [.04, .001, .025, .002]
Adjusted  [.05, .004, .05, .006]
```

**Arithmetic PASS. Overall decision rule FAIL under P0-8.**

The current aggregate estimand weights contamination at \(16/24\) and partial transfer at \(8/24\). This is explicitly documented. It should remain frozen and clearly distinguished from equal weighting of the two experiment families.

---

## 6. Runtime and cluster safety

I measured full development block 0 using one BLAS thread, including generation, fitting, scoring, packing and validation. No result files were written.

| Experiment | Cells | First timing | Second timing |
|---|---:|---:|---:|
| A | 40 | 2.456 s | 2.815 s |
| B | 20 | 7.573 s | 7.292 s |
| C | 24 | 10.251 s | 10.718 s |
| **Total** | **84** | **20.281 s** | **20.826 s** |

Separate in-memory summary and Markdown rendering took approximately 0.26 seconds for one block.

The 20 omitted B cells required another 6.93 seconds.

| Configuration | Estimated per block | 32 blocks serial | Four nodes, eight blocks each |
|---|---:|---:|---:|
| Current implementation | 20–21 s | 11 min | 2.7–2.8 min |
| Expanded B grid | 27–29 s | 15 min | 3.6–3.9 min |
| Conservative planning allowance | 60 s | 32 min | 8 min |

The expanded-grid estimate excludes the additional bridge and pooling refits.

**A 30-minute allocation per worker appears comfortably sufficient on comparable CPUs.** Actual node speed, queue configuration and filesystem latency have not been measured.

Current serialized shard volume is approximately 475 KB per block, or 15.2 MB for 32 blocks before summaries. Disk consumption is modest.

Cluster implementation checks:

- Single-thread BLAS initialization precedes numerical imports.
- Exclusive directory claims prevent concurrent writers to one shard.
- Temporary filenames include host, PID and UUID.
- Publication uses `fsync` followed by `os.replace`.
- Resume validates existing shards.
- Duplicate IDs, reidentified duplicate draws and stale package digests are rejected.
- No network-dependent computation was found.

The computational implementation is suitable for a small CPU cluster after the scientific and provenance blockers are resolved.

---

## 7. Paper isolation

I inspected imports across all 28 Python files under `src/`, `scripts/` and `tests/`, plus textual references in those directories and `README.md`.

| External project | Executable imports | References in audited implementation |
|---|---:|---:|
| Paper 1 `SC-OLH-KG` | 0 | 0 |
| Paper 2 `Bidirectional_Meta_Pruner` | 0 | 0 |
| Paper 3 `Paper3_Research_Program` | 0 | 0 |

**PASS for executable isolation.**

The existing `workflow/ROADMAP.md:5,17` explicitly names other papers to document isolation. Therefore, a literal claim of zero textual references throughout the entire repository would be inaccurate.

---

## 8. Verification commands and outputs

### Git and source inspection

```bash
git rev-parse HEAD
git --no-optional-locks status --short --untracked-files=all
git diff --stat 86ac8af7
git diff --numstat 86ac8af7
git diff --check 86ac8af7
git diff 86ac8af7 -- src/metaprior_var/benchmarks.py
git diff 86ac8af7 -- src/metaprior_var/transfer.py
git diff 86ac8af7 -- src/metaprior_var/{likelihood,baselines}.py
git diff 86ac8af7 -- src/metaprior_var/{benchmarks,summary,shards}.py
git diff 86ac8af7 -- src/metaprior_var/theory.py
git diff 86ac8af7 -- README.md workflow
git ls-files -o --exclude-standard -- scripts src tests
```

```text
HEAD = 86ac8af7d8a44f329d16e57df1a52f92e982a039
10 modified files
11 untracked files
555 insertions, 94 deletions in tracked diff
git diff --check = PASS
```

The new scripts, modules and tests were inspected directly with `nl -ba`, alongside the frozen ruling, triage, roadmap, workflow records and build report.

The PDF attachment was inspected using `pdfinfo` and `pdftotext -layout` with standard output.

### Read-only pytest

The main verification command was:

```bash
env PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    PYTHONPATH=src \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
python3 -B -m pytest \
    -p no:cacheprovider -p no:tmpdir -s -q \
    --ignore=tests/test_shards.py \
    -k 'not test_smoke_and_summary and not test_expected_grid_and_shard_validation and not test_mixed_modes_rejected_even_across_distinct_blocks and not test_phase05_end_to_end_and_coupling and not test_reject_damaged_stale_or_overlapping_inputs'
```

```text
111 passed, 5 deselected in 16.27s
```

Additional independent targeted invocations:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -B -m pytest -s -q -p no:cacheprovider tests/test_phase05.py
```

```text
24 passed in 1.64s
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src python3 -B -m pytest -q \
-p no:cacheprovider -p no:tmpdir -s \
tests/test_phase05.py tests/test_phase05_study.py \
-k 'invariant or exact_walsh or materiality or scoring_truth or frozen_design'
```

```text
9 passed, 22 deselected in 1.54s
```

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -B -m pytest -s -p no:cacheprovider --assert=plain -q \
tests/test_phase05_study.py \
-k 'not end_to_end and not reject_damaged' \
tests/test_phase05.py::test_two_slope_newton_matches_independent_profile_lbfgsb
```

```text
6 passed, 2 deselected in 1.21s
```

These targeted tests overlap the main suite. Their counts should not be added.

Initial targeted invocations using normal pytest capture stopped before collection because the read-only environment could not create capture files. The `-s` invocations succeeded.

**I do not independently certify the build report's 145/145 claim.** Its filesystem-writing tests were excluded under your strict read-only instruction. I exercised the relevant validation logic in memory and checked the existing smoke artifacts separately.

### Exact in-memory V2 replay, RNG comparison and V3 timing

The following is the verification body used for the second full replay, executed through `python3 -B -c` with the environment shown below. It constructs the historical package in memory.

```bash
env PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -B -c '
import sys,types,subprocess,time
from pathlib import Path
from metaprior_var import benchmarks as b,shards as s,phase05 as p,phase05_summary as t
h=sys.modules["head4"]=types.ModuleType("head4")
h.__path__=[]
for k in "kernels likelihood archive theory transfer baselines benchmarks shards summary".split():
 m=sys.modules["head4."+k]=types.ModuleType("head4."+k)
 setattr(h,k,m)
 m.__package__="head4"
 exec(subprocess.check_output(["git","show","86ac8af7:./src/metaprior_var/"+k+".py"]),vars(m))
for e in b.EXPERIMENTS:
 assert all(s.config_fingerprint(e,u)==h.shards.config_fingerprint(e,u) for u in (True,False))
 a=h.benchmarks.run_block(e,0)
 z=b.run_block(e,0)
 s.validate(h.shards.pack(e,0,False,a))
 h.shards.validate(s.pack(e,0,False,z))
 changes=[(d["max_curvature"],y["protected"][k]["max_curvature"]) for x,y in zip(a,z) for k,d in x.get("protected",{}).items()]
 assert all(u==0 and v<0 for u,v in changes)
 for x in z:
  for d in x.get("protected",{}).values(): d["max_curvature"]=0.
 print(e,len(a),len(changes),s.encode(a)==s.encode(z),flush=True)
def keys(ids,spec):
 return {repr(g.bit_generator.state) for n in ids for i,j0,j1 in spec for j in range(j0,j1) for g in b._streams(b.EXPERIMENTS[i],n,j)}
a=keys(range(32),[(0,0,2),(1,0,4),(2,0,85),(3,0,17)])
z=keys(range(32,64),[(1,0,4),(3,1,17)])
print(len(a),len(z),len(a&z))
data=[]
for e in p.EXPERIMENTS:
 start=time.perf_counter()
 d=p.pack(e,0,False,p.run_block(e,0))
 p.validate(d)
 data.append(d)
 print(e,len(d["rows"]),len(s.encode(d)),time.perf_counter()-start,flush=True)
print("gate",t.summarize(data)["materiality"]["passed"])
'
```

Output:

```text
sign_reversal 24 48 True
partial_transfer 16 32 True
allocation_sqrt2b 85 0 True
spectral_and_contamination 18 32 True
17280 3200 0
exp05a_scale_allocation 40 66510 2.8152915179962292
exp05b_multipair_partial 20 173354 7.2923207889834885
exp05c_ladder_confirmation 24 234948 10.718192819011165
gate None
```

The `True` values establish equality after removing the identified curvature difference. The initial independent recursive comparison established that curvature was the only changed row field.

### Missing-grid feasibility check

```bash
env PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -B -c '
from metaprior_var import phase05 as p
from time import perf_counter
grid=[dict(B=B,n_s=B//r,r_s=r,b=b,N=N,r=t) for b in p.AMPLITUDES for B in (64,128) for r in (2,4,8,16,32) if (B,B//r,r) not in p.ARCHIVE_BUDGETS for N,t in p.TARGET_BUDGETS]
start=perf_counter()
rows=list(p._multipair(0,grid))
print(len(rows),sorted({(x["cell"]["B"],x["cell"]["r_s"]) for x in rows}),min(len(x["mse"]) for x in rows),perf_counter()-start)
'
```

```text
20 [(64, 2), (64, 16), (64, 32), (128, 2), (128, 32)]
22 6.929611517989542
```

### Materiality counterexamples

```bash
env PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -B -c '
from metaprior_var import phase05 as p, phase05_summary as t
for label in ("equality","pooled","selection"):
 def row(k):
  r={m:{"fitted_full_d":.5} for m in t.CONTROLS}
  for i,m in enumerate(t.CHALLENGERS):
   x={"equality":.475,"pooled":(.65 if k.get("rho")==1 else .4),"selection":[.6,.4,.6][i]}
   r[m]={"fitted_full_d":x[label]}
  return dict(cell=k,regret=r)
 g=t._materiality([[row(k) for k in p.cells(t.CONFIRMATION)]]*32,list(range(32,64)),False)
 print(label,g["passed"],g["candidates"],g["contrasts"][0]["ucb95"],g["contrasts"][0]["p_holm"],g["adverse"]["coherent_adversarial"][t.CHALLENGERS[0]]["ucb95"])
'
```

Observed results:

| Fixture | Overall decision | Relevant evidence |
|---|---|---|
| Equality | PASS | UCB `−0.02500000000000019`, Holm `0.0` |
| Pooled harm | PASS | Group UCB `−0.016666666666666607` |
| Method selection | PASS | Four-state `False`, three-state `True`, protected `False` |

### Additional in-memory and artifact checks

Using the same read-only Python environment, I exercised `phase05.load_shards`, `phase05.pack`, `phase05_summary.summarize`, the existing `test_phase05.py` fixtures, historical solver imports through `git show`, independent primal Hessians, adaptive quadrature, and full-cube Walsh projections.

| Verification | Observed result |
|---|---|
| Existing `/tmp/phase05_smoke_check` | 3 valid shards, 8 cells, gate `None` |
| Existing smoke coupling test applied directly to those artifacts | PASS |
| Duplicate experiment/block | Rejected |
| Relabeled overlapping data | Rejected |
| Recomputed checksum with stale digest | Rejected |
| Mixed Python/NumPy/SciPy producer metadata | **Accepted** |
| Empty effective priors | **Unmerged** |
| Zero-observation narrow clipping | **Prior mismatch reproduced** |
| Nonempty zero-direction calibration | **5.0 versus expected 4.525** |
| Historical block-0 slope comparison | 112/112 within tolerance |
| Historical contamination aggregate | 8 fitted wins, 14 oracle wins |
| Historical fitted contrast | −0.0279552411244 |
| Historical oracle contrast | −0.0902366564121 |
| Historical harm-margin input | 0.0 |
| Final Git inventory versus initial inventory | Unchanged |

The exact tied-MAP reproducer was:

```bash
PYTHONPATH=src python3 -B -c '
import numpy as n
from metaprior_var.theory import decode_pair_invariant as d
X=n.array([[-1,-1,-1],[1,-1,1],[1,-1,-1],[1,-1,1]])
print([d([(X,n.array([5,4,5,3])*c,4)],.4,0.) for c in (1.,.1)])
'
```

```text
[(0, 1), (0, 2)]
```

The textual isolation search was:

```bash
rg -n -i \
'sc[-_ ]?olh[-_ ]?kg|bidirectional[_ -]?meta[_ -]?pruner|paper[_ -]?[123]\b|paper3_research_program' \
src scripts tests README.md
```

```text
No matches
```

---

## 9. Final disposition

The original scientific direction remains viable. The calculation of the skew correction, repaired covariance energy, Bayesian slope kernels, invariant information coefficient and active-pair projection survived independent scrutiny.

The experiment currently lacks the controls and design separation needed to establish its central mechanism convincingly. The confirmation gate also permits an outcome inconsistent with the designated primary method.

**Repair the eight P0 findings, freeze the corrected implementation and repeat the independent audit before consuming blocks 32–63.** The unchanged confirmation seeds remain available for that purpose.

| Decision field | Result |
|---|---|
| `p0_count` | 8 |
| `p1_count` | 8 |
| `p2_count` | 4 |
| `new_direction_proposed` | no |
| `disagreement_status` | minor |
| `goal_achieved` | no |
| `verdict` | `needs_targeted_fix` |
| Cluster confirmation | **HOLD** |
| Phase 1 | **HOLD** |