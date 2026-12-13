# Variance transfer under limited replication

Phase 0 estimates log variance from independent Gaussian simulation batches.
All code is local to this package. It uses Python 3.10, NumPy and SciPy, with
pytest for deterministic verification. No installation or external data are required.

## Running the checks

From this directory, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3.10 -m pytest -v tests/
```

The suite exercises a paired reversal smoke block, full block-0 panels for
the other experiments, and simulated overlapping shard publications.
To run the paired smoke check independently, use a dedicated output directory.

```bash
/usr/bin/python3.10 scripts/run_phase0_pilot.py --smoke --out-dir scripts/phase0_smoke
/usr/bin/python3.10 scripts/summarize_phase0.py --out-dir scripts/phase0_smoke
```

## Cluster shards

Reserve full blocks for scheduleurm on node001–node006, with one CPU process per
shard, no GPU and one thread for each BLAS runtime. The scripts set all three
thread variables before importing numerical libraries. Inside a remote job use

```bash
PY=/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017/bin/python
"$PY" scripts/run_phase0_pilot.py --experiment all --block-start "$START" --block-count "$COUNT" --out-dir "$OUT"
```

Assign disjoint zero-based ranges. Run a single summary after all workers finish.

```bash
"$PY" scripts/summarize_phase0.py --in-dir "$OUT" --out-dir "$OUT"
```

Each worker claims its shard by atomically creating a hidden directory
`.phase0_…json.lock`. Contending retries fail explicitly. The worker flushes
and syncs a unique file beside the destination before atomic replacement.
Normal exits and exceptions release the claim. If a worker is killed, verify it
has stopped before removing its empty claim directory and retrying.

Resume checks the SHA-256 checksum, schema fingerprint, filename, exact cell
set, methods and diagnostic fields. A retry skips valid shards and replaces
invalid ones. The summary rejects active claims, duplicate blocks, invalid
shards and mixed smoke/full inputs. Version 2 is incompatible with the old
design. Use a fresh output directory for a changed design.

| Experiment | Rows per full block | Design |
|---|---:|---|
| `sign_reversal` | 24 | 150 signs, two amplitudes, six site/replication allocations, both hidden polarities |
| `partial_transfer` | 16 | 100 signs, four regimes and four equal-budget allocations |
| `allocation_sqrt2b` | 85 | 60 signs, three budgets, signed and fair random signs, plus a weak-signal sweep |
| `spectral_and_contamination` | 18 | Two ordered truths and four contamination types at four fractions |

Each row reports `mse` on 256 fresh sites with analytic truth. Reversal,
partial transfer, spectral and contamination also report `mse_clipped` for
every forecast clipped to the same interval [−L/2, L/2]. The widths are
2b, 2.4, 1.2 and 1.9 respectively. The original protected forecasts retain
their internal prequential clipping. The fixed zero predictor in reversal
has MSE b² in either world and joint root risk 2b.
Streams for sources, target design, responses, panels and menus are
separate and keyed by experiment and block. Cells within a block may share
data. No cell, replication, world or evaluation site counts as another block.
The paired sign worlds use identical archive bytes, the same frozen fit, a
balanced target design and the same fresh panel. Independent noise draws are
assigned to polarities in random order. The estimator receives no world label,
filename, seed or truth. The reported labels and archive hashes are for scoring.

## Fixed design choices

* The usual source archive has 24 tasks of 16 sites with four replications.
  Its sign-cube fit profiles task intercepts and screens up to six mains and
  eight explicit pairs. Each task with at least two sites contributes signed
  correlations divided by site count and off-diagonal U-statistic energy.
  The screen divides each task-averaged channel by its own dictionary-wide
  MAD times 1.4826 (floor 1e-12) and ranks the larger of absolute signed
  and positive energy scores. Mains use the null Gamma score. For pairs,
  the screen removes the pooled first-order main effects, then centers the
  bounded relative residual 2(t−1)/(t+1) where t is adjusted sample variance
  divided by its weighted task mean. This limits outlier influence before
  squaring. All screening inputs come from sources. Retained Walsh terms
  have a Gaussian common coefficient prior of variance 0.0625. Four regularized
  Laplace EM updates estimate diagonal task variances, with one pseudo-task
  of second moment 0.01. The joint fit retains within-block mean uncertainty
  from the Schur complement and drops cross-block covariance. Each run uses
  fixed settings. Block 0 informed the screening design and serves as a
  development check. A one-site task with a free intercept supplies no
  support information.
  An empty block uses its cold prior for both structure and signed states.
  Partial transfer and contamination record `screen_recall` and one-based
  `screen_ranks` against clean target support after fitting. Terms follow
  generating order, including the shifted target pairs in the support-shift
  regime. Summaries average these diagnostics over independent blocks.
* The cold main and pair kernels each have integrated variance 0.5. The cold
  pair term uses rank one. The selected basis keeps source costs off the
  target path. Each dense target fit costs O(d N² + N³) for fixed basis size.
  Sequential predictions refit every prefix. The common intercept variance is
  four and the cold fraction is 0.05. Numerical jitter is only a fallback for
  a failed prior Cholesky within the roundoff tolerance.
* Gamma EB uses Laplace modes and evidence. Quadrature integrates the original
  factor likelihood. Both omit common data constants. The raw challenger uses
  each response once with known zero mean in the reversal experiment. A shared
  unknown intercept uses multiple brackets and selects the local mode with
  lowest joint negative log posterior among the candidates. The Gaussian
  control uses corrected log variance and trigamma noise. The original signed
  slopes retain penalty 1e-6. `Signed1SlopeGammaReg` and `Signed2SlopeGammaReg`
  use a preregistered penalty of 0.5 times squared slope norm, corresponding
  to independent standard-normal priors.
  The sparse functional ANOVA and dimension-scaled RBF controls use regularized
  target-only MAP fits with Laplace evidence.
* The partial regimes use three main effects of magnitude 0.15 and two pair
  effects of magnitude 0.25 in the flip cases. The other cases use three pairs.
  Random pair signs are independent across terms and tasks. Support shift moves
  the three pairs while retaining all three mains. Only the diagnostic oracle
  gets a regime-specific mask. It uses structure for flipped or randomized
  directions and cold for replaced support. In reversal it always receives
  cold mains and structural pairs. It has no target sign.
* Allocation draws the true pair uniformly. It records exact sign-marginalized
  MAP recovery, the signed or U-statistic decoder, and the general screen's
  recall. The first two use the theorem's known baseline. The target has 16
  sites with two replications. For each budget the source replication counts
  are 2, 4, 8, 16 and 32. Both sign laws use b = 0.25, 0.26 and 0.45 at
  B = 32 and 64, and b = 0.25 at B = 128. The original 40 streams retain
  their indices. Fair signs also use b = 0.10 at all budgets for positive
  Theorem 1 lower bounds. Only fair signs report `r_star_weak_random_sign`.
  At B = 128 the continuous optimum is 15.508, the weak coefficient peaks
  at r = 16 on the grid, and exact J at b = 0.25 peaks at r = 8.
* Ordered schedules are inverse orthonormal DCT-II transforms of 64 independent
  uniform scores. Truth is 0.6 times the first or last score. The four OAK
  controls have unit integrated variance under their respective final-coordinate
  product references. The fifth control `raw_oak_depnorm` divides the raw
  non-intercept kernel by its deployment diagonal mean (0.89102001285).
  Cosine quadrature integrates the dependent raw coordinates using the
  characteristic function of the independent uniform generating scores.
  Decay uses zero-based frequency indices, exponent one and permutation seed 739.
  The ordered controls use 28 sites with four replications, plus eight-component
  DCT and training-only FPCA regressions.
* Contamination uses 16 sites with two replications. A fixed fraction of tasks
  has independent component sign changes, coherent reversal, disjoint support
  or random outliers. Within a block all methods and corruptions use the same
  target and 200-candidate menu. Each variance method shares all three means.
  The primary `fitted_full_d` uses all coordinates, unit ridge on slopes and
  a free intercept. `fitted_known_support` preserves the two-coordinate fit
  with its original penalized intercept. `oracle` uses the exact mean.
  Each is scored by true Gaussian 95% VaR regret using multiplier 1.64485. This
  diagnostic assumes Gaussian outputs and gives no pointwise safety certificate.

## Interpretation

`phase0_summary.json` holds root-of-aggregate-MSE, paired block mean differences,
two-sided 95% t intervals, adverse tails, one-sided 95% upper bounds and
theorem diagnostics. `phase0_report.md` includes every available reference for
each focal method, both MSE panels where applicable, and all three regret
comparisons. Choose `--harm-fraction h` before evaluating. The harm contrast is method loss minus
(1 + h) times reference loss. The default h = 0 requires a strictly negative
upper bound. Intervals need at least two blocks. Pilot comparisons are pointwise
and exploratory.

Theorem 1 compares exact decoder error with information bounds. For 1,770
pairs, a positive lower bound requires J < log(885) ≈ 6.786. An upper bound
below one requires J > 128 log(1769) ≈ 957.206. These conditions cannot
hold together. All B = 128, b = 0.25 rows give [0, 1]. The separately
labeled `supplemental_affinity` interval bounds uniform-prior MAP error
using pairwise Hellinger affinity. It leaves the original theorem bounds and
compatibility checks unchanged. The derivation is in `theory.py`.

Theorem 2 checks the sum of the two root risks, with separate raw and contrast benchmarks.
Theorem 3 checks the conditional MGF and expected cumulative Gamma KL. Its
learning rate uses a fixed batch schedule and the known interval width
(2b, 2.4 or 1.9). The summary averages over blocks before selecting an expert
and uses simultaneous Bonferroni t limits across experts. The guarantee is in
expectation. Fresh predictions average clipped prefix forecasts. The iid
online-to-batch implication does not extend to balanced dependent designs,
terminal refits, RMSE or decision regret.

## Replaying Phase 0

Development blocks 0–31 remain frozen. The V2 regression compares all 143
block-0 cells, the canonical JSON summary and the Markdown report against
SHA-256 hashes from `86ac8af7` (Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3,
single-threaded BLAS). V2 preserves the historical zero floor on maximum
curvature. V3 records the exact maximum, including negative values.

The reconciliation script regenerates only the reversal, partial-transfer
and contamination inputs and fits the archive and two slope controls.
It records the supplied historical assignment of `be783e36` to blocks 0–8
and 10–31 and `54893e36` to block 9. It replays both solvers on each block.
The ledger separates failed L-BFGS-B fits from the paired prediction, MSE
and menu-index comparisons. Omitting the range replays all 32 blocks.

```bash
python3 scripts/reconcile_phase0_solver.py --block-start 0 --block-count 2 --out-json /tmp/reconcile_b0_1.json
```

## Phase 0.5 study

The runner writes version-3 shards under a separate prefix. Smoke uses
development block 0 by default and covers ten cells, including the strong
archive arm and both spectral controls. Use a fresh directory for a new build.

```bash
python3 scripts/run_phase05_study.py --block-start 0 --smoke --out-dir /tmp/phase05_smoke_v2
python3 scripts/summarize_phase05.py --out-dir /tmp/phase05_smoke_v2
```

The runner accepts `--experiment`, `--block-start`, `--block-count` and
`--out-dir`. Smoke rejects reserved blocks 32–63. Full runs default to
block 32 and require `--allow-dev-blocks` for any block below 32.
Use disjoint worker ranges and keep smoke and full shards separate.

### Producer identity

Each V3 configuration fingerprint covers the experiment, schema, grid and
a producer fingerprint over `source_digest`, `git_commit`, `git_dirty`,
`solver_version`, `python_version`, `numpy_version` and `scipy_version`.
The source SHA-256 covers every Python file recursively in `src/metaprior_var/`
and both V3 scripts, sorted by relative POSIX path from this directory.
Resume validates the current producer. Summaries require one identical
producer record across every input, matching sources, complete grids and
distinct block data.

For a Git-free deployment, capture `code_provenance()` from the reviewed
checkout before copying the sources. Ship that JSON as
`src/metaprior_var/PRODUCER_MANIFEST.json` in the deployment. Only its Git
commit and dirty flag are imported, after checking the source digest.
A stale manifest stops execution. Runtime and solver versions are always
measured locally. Without Git or a manifest, the Git fields are `unknown`
and `null`.

### Frozen designs

| Experiment | Cells per full block | Shared draws and comparisons |
|---|---:|---|
| `exp05a_scale_allocation` | 40 | One pair, source signs, indexed source and target draws, panel and nuisance levels |
| `exp05b_multipair_partial` | 40 | Three mains, three disjoint pairs, task and target signs, indexed draws, levels, panel and menu |
| `exp05c_ladder_confirmation` | 24 | One archive per partial regime and one paid target and menu across all contamination cells |
| `exp05d_spectral_diagnostic` | 2 | Low and high frequency negative controls on common schedules, noise and rotation |

In A and B every block uses the two archive budgets 64 and 128, replication
counts 2, 4, 8, 16 and 32, and amplitudes 0.25 and 0.40. Each experiment draws
one pool of 64 sites and 32 standard-normal replications per source task,
then takes the corresponding site and replication prefixes. Sites, signs,
standardized noise and evaluation draws stay fixed across amplitudes.
A sets source intercepts to zero or the same unit-normal draws. Its known
and invariant decoders use the stated amplitude and fair sign prior.
The latter integrates out scale and resolves numerical ties lexicographically.

B scales source intercepts by 0.5. Both target budgets (14×4 and 16×2) share
the archive fit, the indexed target sites and noise, and a 200-choice menu.
The prespecified strong arm is `B=128, n_s=16, r_s=8, b=0.40`. The summary
counts one pair-recall value per independent block and compares its mean
with **0.80**. All low-recall cells remain in the analysis.

B measures squared error on the three active Walsh coefficients. A full-rank
solve recovers coefficients using the intercept, mains, explicit pair terms
and cold pair kernel sections. The evaluator checks reconstruction before
scoring. Protected methods use actual prefix weights and pre-clipping fresh
predictions for this diagnostic. The rank-one floor applies in expectation
over target signs for a single frozen direction. Realized losses can be lower.

D compares the zero predictor with skew-corrected raw OAK, flat, decaying
and permuted DCT priors and an independent orthogonal rotation with the
same decay weights as DCT. The DCT, training-only FPCA and random-rotation
linear fits each use eight coordinates and unit mean training energy.
The random controls share a rotation. These negative controls are excluded
from the materiality gate.

### Predictors and ablations

B and C share unconditional pooling, both signed two-slope controls
(penalties 1e-6 and 0.5) and the complete ladder. Paired results isolate
skew correction, removal of trace normalization, full versus diagonal Q
under both fixed and calibrated borrowing, calibration under diagonal Q,
and addition of the fourth state to each diagonal three-state model.

Empty source blocks collapse to cold before fitting. The corresponding
prior masses are summed for evidence, state probabilities and sequential
penalties. A retained zero direction keeps the calibrated residual covariance.
With zero observations the protected forecast is the exact prior mixture.
Observed prefixes use predeclared clipping widths of 3.3 in B and 2.4 or
1.9 in C. The intercept-only correction uses the intercept covariance
of four. The centered correction is its complement in the full update.
Both are invariant to unrelated prediction sites.

Deployable predictors use the source fit, paid contrasts and prediction
sites. B's support oracle uses unsigned columns with unit coefficient
variance. Screened ridge uses variance 1/p for p retained features. C's
block oracle uses a prespecified mask. Bias and spatial MSE use 256 fresh
sites. All variance methods share one fitted full-dimensional target mean
for operational scoring. Oracle and known-support means are diagnostics.

### Materiality decision

Only complete, non-smoke C blocks **32–63** can decide the gate. The
primary endpoint is Gaussian 95% VaR regret with the shared `fitted_full_d`
mean. Each independent block contributes one equal-cell mean across the
eight partial and sixteen contamination cells. The paired difference
subtracts the control. A, B and D are diagnostic.

**Only `PRIMARY = DiagQ_4State_Skew` determines `gate["passed"]`.**
The three-state calibrated and protected four-state results are diagnostic.
Holm adjustment covers exactly **21 primary superiority contrasts**, three
reported challengers × seven controls. The controls are corrected global
calibration, global warm/cold, Bayesian two-slope, regularized signed
two-slope, screened per-pair ridge, diagonal random effects and cold OAK.
Each primary comparison requires Holm p ≤ 0.05 and a one-sided Student
95% upper bound strictly below −0.025 with a 1e−12 equality guard.

Separately, each challenger has five pointwise adverse checks against
corrected cold OAK (support shift and each corruption averaged over
ρ = 0.25, 0.5 and 1) and four pointwise vetoes at ρ = 1, one per corruption.
Each upper bound must be ≤ +0.025. Across the three reported challengers
these are 15 grouped checks and 12 vetoes outside the Holm family.
The primary method must clear all seven superiority tests and all nine
pointwise checks. Smoke and partial runs report **NO DECISION**.
