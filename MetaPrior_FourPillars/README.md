# Variance transfer under limited replication

Phase 0 estimates log variance from independent Gaussian simulation batches.
All code is local to this package. It uses Python 3.10, NumPy and SciPy, with
pytest for deterministic verification. No installation or external data are required.

## Running the checks

From this directory, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3.10 -m pytest -v tests/
```

The suite includes one paired sign-reversal smoke block with both polarities,
the complete comparator panel, and a summary. To run that check independently,
use a dedicated output directory.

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
"$PY" scripts/summarize_phase0.py --in-dir "$OUT" --out-dir "$OUT"
```

Assign disjoint zero-based ranges. Run the summary once after the jobs finish.
Each experiment and block has one atomic checksummed JSON file. Repeating a
range skips complete valid files and replaces truncated ones. A fit failure
stops the job without marking its block complete. Keep smoke and full output
separate. The summary rejects duplicate blocks and invalid input. Use a new
directory for a changed design.

| Experiment | Rows per full block | Design |
|---|---:|---|
| `sign_reversal` | 24 | 150 signs, two amplitudes, six site/replication allocations, both hidden polarities |
| `partial_transfer` | 16 | 100 signs, four regimes and four equal-budget allocations |
| `allocation_sqrt2b` | 40 | 60 signs, ten source allocations, two amplitudes and two polarity laws |
| `spectral_and_contamination` | 18 | Two ordered truths and four contamination types at four fractions |

Each row reports integrated squared error on 256 fresh sites with analytic
truth. Streams for sources, target design, responses, panels and menus are
separate and keyed by experiment and block. Cells within a block may share
data. No cell, replication, world or evaluation site counts as another block.
The paired sign worlds use identical archive bytes, the same frozen fit, a
balanced target design and the same fresh panel. Independent noise draws are
assigned to polarities in random order. The estimator receives no world label,
filename, seed or truth. The reported labels and archive hashes are for scoring.

## Fixed design choices

* The usual source archive has 24 tasks of 16 sites with four replications.
  Its sign-cube fit profiles task intercepts and screens up to six mains and
  eight explicit pairs using pooled signed scores and the off-diagonal energy
  of within-task Gamma scores. The screen is offline. Retained Walsh terms
  have a Gaussian common coefficient prior of variance 0.0625. Four regularized
  Laplace EM updates estimate diagonal task variances, with one pseudo-task
  of second moment 0.01. The joint fit retains within-block mean uncertainty
  from the Schur complement and drops cross-block covariance. The tuning budget
  is zero. A one-site task with a free intercept supplies no support information.
* The cold main and pair kernels each have integrated variance 0.5. The cold
  pair term uses rank one. The selected basis keeps source costs off the
  target path. Each dense target fit costs O(d N² + N³) for fixed basis size.
  Sequential predictions refit every prefix. The common intercept variance is
  four and the cold fraction is 0.05. Numerical jitter is only a fallback for
  a failed prior Cholesky within the roundoff tolerance.
* Gamma EB uses Laplace modes and evidence. Quadrature integrates the original
  factor likelihood. Both omit common data constants. The raw challenger uses
  each response once with known zero mean in the reversal experiment. A shared
  unknown intercept is also supported. The Gaussian control uses the corrected
  log variance and trigamma noise. Signed slopes have ridge penalty 1e-6.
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
  sites with two replications. The square-root optimum applies to the weak-signal
  coefficient. Finite-amplitude J and empirical optima may differ.
* Ordered schedules are inverse orthonormal DCT-II transforms of 64 independent
  uniform scores. Truth is 0.6 times the first or last score. The four OAK
  controls have unit integrated variance under their respective final-coordinate
  product references. Raw coordinates need not be independent in deployment.
  Decay uses zero-based frequency indices, exponent one and permutation seed 739.
  The ordered controls use 28 sites with four replications, plus eight-component
  DCT and training-only FPCA regressions.
* Contamination uses 16 sites with two replications. A fixed fraction of tasks
  has independent component sign changes, coherent reversal, disjoint support
  or random outliers. Within a block all methods and corruptions use the same
  target and 200-candidate menu. The shared mean fit uses ridge regression on
  the last two coordinates and a constant. Both fitted and oracle means are
  scored by true Gaussian 95% VaR regret using multiplier 1.64485. This
  diagnostic assumes Gaussian outputs and gives no pointwise safety certificate.

## Interpretation

`phase0_summary.json` holds root-of-aggregate-MSE, paired block mean differences,
two-sided 95% t intervals, adverse tails, one-sided 95% upper bounds and
theorem diagnostics. `phase0_report.md` gives a compact view. Choose
`--harm-fraction h` before evaluating. The harm contrast is method loss minus
(1 + h) times reference loss. The default h = 0 requires a strictly negative
upper bound. Intervals need at least two blocks. Pilot comparisons are pointwise
and exploratory.

Theorem 1 compares exact decoder error with information bounds. Theorem 2
checks the sum of the two root risks, with separate raw and contrast benchmarks.
Theorem 3 checks the conditional MGF and expected cumulative Gamma KL. Its
learning rate uses a fixed batch schedule and the known interval width
(2b, 2.4 or 1.9). The summary averages over blocks before selecting an expert
and uses simultaneous Bonferroni t limits across experts. The guarantee is in
expectation. Fresh predictions average clipped prefix forecasts. The iid
online-to-batch implication does not extend to balanced dependent designs,
terminal refits, RMSE or decision regret.
