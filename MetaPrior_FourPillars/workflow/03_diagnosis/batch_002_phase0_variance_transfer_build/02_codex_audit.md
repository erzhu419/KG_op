# Paper 4 Phase-0 — Independent Forensic Audit

**Verdict: `FAIL_FIX_REQUIRED`**

The core Gamma-Laplace mathematics passes independent numerical verification. I found no target-polarity leakage or prohibited cross-paper imports. The launch blockers concern **experimental fairness and shared-directory execution safety**.

Inspected all **19 Python files, 2,892 lines**, against the three reference specifications. **55 tests passed**, with two filesystem-writing tests deliberately excluded. All additional probes ran in memory. No files were written.

## P0 — Must fix before cluster launch

### P0-1. The decisive signed baselines are materially underregularized

**Files:** `baselines.py:51–120`, `benchmarks.py:126–130`

Both signed controls inherit `ridge=1e-6`. Their profile likelihood and derivatives are correct, but the penalty provides effectively negligible regularization.

I independently reran the four partial-transfer regimes at \(N=16,r=2\), block 0, changing only the ridge penalty.

| Method | Default MSE | Ridge 0.5 MSE |
|---|---:|---:|
| GammaEB | 0.543293 | — |
| Protected | 0.425241 | — |
| GlobalWarmCold | 0.509811 | — |
| Signed1SlopeGamma | 0.504892 | **0.383829** |
| Signed2SlopeGamma | 0.640191 | **0.352468** |

The maximum absolute two-slope coefficient fell from **7.465 to 0.807**.

The two-slope comparator reverses the apparent ranking against both proposed methods. This single block establishes sensitivity, not population superiority or deliberate handicapping.

**Fix:** Retain the original controls and preregister additional regularized signed controls with \(\lambda=0.5\), equivalent to a standard-normal slope prior, or target-training-only validation. Freeze the choice before launching independent blocks.

### P0-2. Protected methods receive an asymmetric information advantage

**Files:** `transfer.py:86,110–112`, `benchmarks.py:116–142,166,219,340`

Only Protected and GlobalProtected receive the known truth range for clipping. For squared loss,

\[
(\operatorname{clip}(h,-L/2,L/2)-g)^2\leq(h-g)^2
\]

whenever the assumed bound holds.

Block 0, \(b=0.05,N=16,r=2\), averaged across both reversal worlds:

| Method | Original MSE | Equally clipped MSE |
|---|---:|---:|
| GammaEB | 0.212480 | 0.004787 |
| GlobalWarmCold | 0.190584 | 0.004524 |
| Signed2SlopeGamma | 1.284693 | 0.004789 |
| Protected | 0.002588 | 0.002588 |
| Fixed zero predictor | 0.002500 | 0.002500 |

The existing comparison confounds aggregation performance with knowledge of the admissible range.

**Fix:** Report both original and equally clipped predictions for every comparator. Include the fixed zero predictor in Exp 0.1.

### P0-3. Shared-directory execution lacks collision protection

**Files:** `shards.py:27–30,40–63`, `run_phase0_pilot.py:28–36`, `summarize_phase0.py:23–27`

Temporary filenames contain only the process PID. Different cluster nodes can have identical PIDs.

An in-memory interleaving of two workers retrying the same shard with identical PIDs reproduced `FileNotFoundError` on the second rename. The completion check and publication are separate operations.

Moreover, I constructed a checksummed 16-row partial-transfer shard containing fabricated cell identifiers and only GammaEB losses. Both `completed()` and `summarize()` accepted it.

**Fix:**

- Use globally unique same-directory temporary filenames and atomic replacement.
- Enforce exclusive shard ownership or disjoint block assignments, including retries.
- Validate the complete expected cell and method sets, plus a frozen configuration fingerprint.
- Run one summarizer after all workers finish.

Disjoint block ranges already avoid the demonstrated shard collision. The current implementation cannot guarantee race-free overlapping execution.

## P1 — Recommended hardening before launch

| Finding | Evidence and recommended fix |
|---|---|
| **Spectral deployment variance mismatch** | `kernels.py:153–173`, `benchmarks.py:267–271`. All four controls have unit integrated variance under their declared references. Independent quadrature over all 2,016 raw-coordinate pairs gives deployment variance **0.891020013** for raw OAK versus **1.0** for all DCT controls, excluding the intercept. Add a deployment-normalized sensitivity comparison. |
| **Archive screening noise imbalance** | `archive.py:93–114`. Both score terms have compatible squared-effect units, but different null dispersion. On 4,095 inactive pairs in block 0, SD of signed² was **0.003406**, compared with **0.016191** for energy. Only one of three active random-sign pairs survived screening. Log support ranks and recall, and evaluate source-only calibration or separate screening quotas. |
| **Empty archive basis changes the signed prior** | `transfer.py:149–155`. At \(n_s=1\), the free intercept correctly eliminates identifiable source effects. Structure falls back to cold, while signed retains only \(0.05K^0\). Block-0 random-sign GammaEB therefore differs from TargetOnlyOAK by up to **0.129692** despite zero recovered information. Collapse empty states to cold or explicitly report this shrinkage effect. |
| **Allocation-law interpretation** | `theory.py:47–54`, `summary.py:195–200`. The displayed \(r^\star\) optimizes the weak random-sign coefficient, yet appears on signed rows too. At \(B=32,b=.45\), both exact \(J\) curves peak at \(r=4\), whereas the weak random-sign optimum is \(7.516\). Label the law correctly and add a weak-signal analytical sensitivity. **36 of 40** current information-bound intervals are the vacuous \([0,1]\). |
| **VaR fitted mean knows true support** | `benchmarks.py:288–311`. The fitted mean uses exactly the two generating coordinates. All methods share this advantage, so within-cell fairness survives. In block 0, fitted-mean RMSE increased from **0.1705 to 0.3169** using full-dimensional ridge. TargetOnlyOAK regret increased from **0.6636 to 1.3365**. Add full-D ridge and label the existing fit as known-support. |
| **Incomplete paired comparator reporting** | `summary.py:33–54,183–188`. DCT8, FPCA8, Isotropic_Gamma and several other controls lack paired comparisons. Include them, especially FPCA8 because it is an explicit falsification control. |

## P2 — Minor notes and verified checks

### Independent gradient audit

Central finite differences independently verified the following maximum absolute errors.

| Quantity | Maximum error | Result |
|---|---:|---|
| `_laplace_gradient`, all symmetric directions | \(1.54\times10^{-10}\) | PASS |
| `SKIMFA_Gamma._objective` | \(1.49\times10^{-10}\) | PASS |
| `DSP_Het_Gamma._objective` | \(1.30\times10^{-10}\) | PASS |
| `Isotropic_Gamma._objective` | \(7.39\times10^{-11}\) | PASS |
| Gamma NLL gradient | \(4.32\times10^{-11}\) | PASS |
| Gamma Hessian | \(4.74\times10^{-11}\) | PASS |

**The disputed factor is correct** at `baselines.py:175–187`. With \(u=v-WSv\),

\[
\nabla_K\log Z
=\frac12(\alpha\alpha^\top-R)
+\frac14(u\alpha^\top+\alpha u^\top).
\]

The implementation's `(G + G.T) / 4` produces exactly this expression. Incorrectly quartering the symmetric first term produced an error of **0.34624**.

### Remaining mathematical and leakage checks

| Component | Audit result |
|---|---|
| `likelihood.py:28–221,284–303` | PASS. Correct Gamma NLL, KL, Hessian, variance division, Laplace evidence, predictive covariance and known-mean raw challenger. No duplicate observation nugget. |
| Trigamma | PASS. \(4.934802200545\) and \(0.934802200545\). |
| Empty target | PASS. Exactly \(Z_b=1,\ w_b=\pi_b\). |
| `kernels.py:22–122` | PASS. Projection error below \(1.2\times10^{-15}\). Rank-1/3 recurrence versus brute force below \(7.2\times10^{-15}\). |
| `archive.py:117–181` | PASS. Independent dense joint-Hessian verification of Schur complement and four EM updates agreed within \(1.8\times10^{-12}\). |
| `transfer.py:79–210` | PASS. Nine masks, separate EB and protected weights, correct learning rate. All eight suffix perturbations preserved forecasts and weights through the perturbed step exactly. |
| Exp 0.1 | PASS. All 12 reversal pairs verified byte-identical archives, identical frozen model, balanced design, evaluation panel, \(L\) and oracle mask. Independent response draws. |
| Exp 0.2 | PASS on implementation algebra. SKIMFA, DSP, Gaussian OAK, GlobalWarmCold and BasisGammaRidge receive the intended observations. Ridge fairness remains P0. |
| Exp 0.3 | PASS. All 40 prescribed cells present. Neither GammaEB nor TargetOnlyOAK receives `truth` or `tau`. |
| Exp 0.4 | PASS on closure capture. `_source` evaluates each lambda immediately. Target bounds \(L=2b,2.4,1.9\) are valid inclusively. Unbounded source outliers do not violate Theorem 3. |
| Paper isolation | PASS. Zero forbidden imports or references across all 19 Python files. |

**Additional minor mathematical defect:** `likelihood.py:248–259` uses a single root search for the optional unknown-mean joint model. With \(Y=[[-1.3,-0.7],[1.99,2.01]]\), \(K=4I\), it returns a stationary point with negative log posterior **2.903138**, while another solution gives **2.201972**. Search multiple profile minima. The pilot's known-mean challenger is unaffected.

## Cluster timing and disk projection

Measured full `block=0` with Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, AMD Ryzen 9 7945HX, and one verified CPU thread. Shards were serialized entirely in memory, including checksum and trailing newline.

| Experiment | Rows | Wall-clock | JSON bytes |
|---|---:|---:|---:|
| `sign_reversal` | 24 | 7.501850 s | 49,483 |
| `partial_transfer` | 16 | 5.399499 s | 26,525 |
| `allocation_sqrt2b` | 40 | 6.540700 s | 20,874 |
| `spectral_and_contamination` | 18 | 9.102385 s | 45,875 |
| **Total** | **98** | **28.544434 s** | **142,757** |

Peak resident memory was **100.14 MiB**. Single-block summary and Markdown serialization added 469,284 bytes.

| Independent blocks | Serial compute | Six nodes, one worker each | Shard disk |
|---:|---:|---:|---:|
| 24 | 11m 25s | **1m 54s** | 3.27 MiB |
| 32 | 15m 13s | **2m 51s** | 4.36 MiB |

These are static whole-block projections using measured local throughput. Remote CPU differences, scheduling, imports, NFS latency and proposed fixes are excluded. No remote jobs were launched. No applicable repository `AGENTS.md` was present, so cluster constraints were checked against the supplied roadmap and harness.

**Disk and memory risk are low.** The main cluster hazard is concurrent publication and stale-shard acceptance.

## Final verdict

**`FAIL_FIX_REQUIRED`**

The mathematical implementation is credible. Correct the matched-information comparison, strengthen the signed controls and secure shared-directory publication before committing Phase-0 results to the algorithm-versus-theory decision.