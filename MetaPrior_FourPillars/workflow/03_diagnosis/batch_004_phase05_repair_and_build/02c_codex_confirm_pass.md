VERDICT: FAIL (P0=1, P1=2, P2=2)

**Cluster confirmation remains on HOLD.** The frozen executable sources match commit `21967f9659990a9359724cf9b4965c9d85e46548`, but the live producer reports `git_dirty=True`. Two prior P1 findings remain partially resolved, and two additional P2 issues were reproduced.

## 1. Independent verification of all 20 findings

| ID | Status | Independent verification evidence |
|---|---|---|
| P0-1 | PASS | **143/143** V2 cells byte-identical against in-memory Git `86ac8af7` replay. Summary SHA-256 `59e74195…`, report `a27796c8…`, both identical. All 128 V3 block-0 curvature maxima negative. |
| P0-2 | **PARTIAL** | All 12 package files and 2 scripts hashed correctly. All seven producer fields affect fingerprints. Mixed metadata rejected. Matching simulated manifest accepted, stale manifest rejected. **Live `git_dirty=True`.** |
| P0-3 | PASS | All 32 regenerated ledger entries matched exactly. **3,583** successful comparisons, maximum prediction difference `4.08364453e-11`, **0/3,072** changed VaR decisions. Exact block-9 failure reproduced. |
| P0-4 | PASS | All seven requested ladder methods implemented. Seven explicit paired contrasts verified independently for MSE, clipped MSE and fitted regret in both B and C. `phase05_summary.py:22–30,94–101`. |
| P0-5 | PASS | All **40/40** B cells completed. Both budgets × five replication counts × two amplitudes × two target budgets. Strong arm `128/16/8/.40`, threshold `.80`, no recall filtering. |
| P0-6 | PASS | Independently reconstructed all 40 A and 20 B archive draws and all 80 target variants. Supports, signs, designs, standardized noise prefixes and panels matched. |
| P0-7 | PASS | Both controls present in `_COMMON` and `_predict`. Verified their MSE and regret outputs in **40/40 B** and **24/24 C** cells. |
| P0-8 | PASS | `gate["passed"] = gate["candidates"][PRIMARY]`. Synthetic candidate outcomes `[False, True, False]` produce overall `False`. Primary-only success produces `True`. |
| P1-1 | PASS | Both-empty archive collapses to one expert with prior `[1]`, marginal `[1,0,0,0]` and zero penalty. One-empty prior `[.625,.1875,.09375,.09375]`. |
| P1-2 | PASS | Symmetric retained-feature archive produced exactly zero coefficient and calibrated diagonal **4.525**, cold diagonal `5.0`. |
| P1-3 | PASS | At `L=.4`, zero-observation four-state and global protected predictions recover `.0646875` and `.1725`. Observed-prefix clipping remains active. |
| P1-4 | PASS | Lattice intercept shift `.248383116658486` invariant across prediction panels. Full decomposition residual ≤ `5.6e-17`. Explicit intercept variance supplied at `transfer.py:278–279`. |
| P1-5 | **PARTIAL** | Original `.4` tie returns `(0,1)` across scales. A new exact-tie counterexample at `b=8` still changes the decoded pair under rescaling. |
| P1-6 | **PARTIAL** | All 32 reserved smoke starts rejected, including with `--allow-dev-blocks`. Development ranges can still cross into confirmation. Legacy V2 CLI also exposes shared streams. |
| P1-7 | PASS | Pooled harm fixture gives grouped UCB `−.01666667`, individual full-contamination UCB `+.150000`, four vetoes and overall `False`. |
| P1-8 | PASS | Both spectral cells completed with nine methods. Matched rotation Gram deviations ≤ `1.78e-15`. All three linear controls rank eight with unit training energy. Excluded from gate. |
| P2-1 | PASS | Empty jointly estimated unknown-mean fit raises `NotImplementedError` through the `f_mode` guard at `likelihood.py:153`. |
| P2-2 | PASS | At `b=30`, scores `[67.86722705,67.98424308,91.36884663]` match independent direct log-sum-exp. MAP `(1,2)`. |
| P2-3 | PASS | Nominal equality yields UCB `−.02500000000000019`, Holm `p=1`, overall `False`. Improvement beyond equality by `1e-10` passes. |
| P2-4 | PASS | Original build report line 24 corrected. Current implementation and documentation distinguish 21 Holm superiority tests, 15 grouped pointwise checks and 12 individual vetoes. |

**Closure tally:** 17 resolved, 3 partially resolved, 2 additional minor findings.

## 2. Remaining findings

### P0-2 — Live producer is dirty

`shards.code_provenance()` independently returned:

```text
git_commit     21967f9659990a9359724cf9b4965c9d85e46548
git_dirty      True
source_digest  3ad5c641b3fe3d46c51e79685edfe49bdad3b876a811ba0ff88eb40813d493dc
python_version 3.10.12
numpy_version  2.2.6
scipy_version  1.15.3
```

Git status was identical at audit entry and exit.

```text
 M workflow/loop_active.json
 M workflow/loop_state_code.json
?? workflow/03_diagnosis/batch_004_phase05_repair_and_build/02c_codex_confirm_pass.md
```

These are workflow orchestration changes. All 14 executable source files independently matched their committed bytes.

However, `phase05.py:495–507` accepts homogeneous dirty or unknown producer identities. The runner also lacks a clean-producer requirement before confirmation.

No physical `PRODUCER_MANIFEST.json` exists in this checkout. Its validation behavior passed independent in-memory testing. The README correctly describes it as a deployment artifact.

**Required before launch:** establish a clean deployment checkout, verify `git_dirty=False`, and capture its validated producer manifest. Reject dirty or unknown confirmation producers.

### P1-5 — Residual scale-dependent MAP tie

`theory.py:183–214` switches to log-mass evaluation only when `b > 8` or its denominator condition triggers. At exactly `b=8`, cancellation still defeats the tie tolerance.

Independent reproducer:

```python
X = np.array([
    [1, 1,-1], [1,-1,-1], [1, 1, 1],
    [1,-1, 1], [1, 1, 1], [1,-1,-1]
])
S2 = np.array([1e-9, 5e-9, 1, 1e-9, .4, 1e-9])

for scale in (1., .1):
    print(decode_pair_invariant([(X, scale*S2, 4)], 8., 0.))
```

| Scale | Returned MAP | Correct lexicographic MAP |
|---:|---|---|
| 1.0 | `(0,2)` | `(0,1)` |
| 0.1 | `(0,1)` | `(0,1)` |

Independent log-sum-exp evaluation confirms the first two scores are mathematically tied. The implementation introduces a `5.84e-9` difference.

This lies outside the frozen experimental amplitudes `.25` and `.40`. The original fixture and `b=30` fixture both pass.

### P1-6 — Confirmation reservation remains incomplete

`scripts/run_phase05_study.py:27–38` checks the starting block without enforcing separation of the entire requested range.

| CLI condition | Observed parser result |
|---|---|
| Smoke starts 32–63 | All rejected |
| Full start 31 without development flag | Rejected |
| Full start 31, count 2, development flag | **Accepted, crosses into block 32** |
| Full start 63, count 2 | Accepted |
| Full start 64 | Accepted |
| Legacy V2 partial-transfer smoke start 32 | **Accepted** |

The legacy runner shares the C experiment's archive streams through `benchmarks.py:252–255` and `phase05.py:342–345`.

All parser probes were intercepted before directory creation or observation generation.

**Required fix:** validate complete block intervals, keep explicit development replays within 0–31, and protect the shared legacy streams.

## 3. Additional findings

### NEW P2-5 — Inclusive adverse threshold has floating-point asymmetry

`phase05_summary.py:172` uses an unguarded `upper <= ADVERSE_TOL`.

Two mathematically identical `+0.025` adverse differences produce different decisions.

| Challenger | Cold | Computed UCB | Gate |
|---:|---:|---:|---|
| `.525` | `.500` | `.025000000000000022` | FAIL |
| `.150` | `.125` | `.024999999999999994` | PASS |

All superiority comparisons passed in both synthetic panels. Apply a consistent numerical tolerance to the inclusive adverse boundary.

### NEW P2-6 — Smoke reporting overstates input coverage

`phase05_summary.py:408–410,430–431` hardcodes a single development block and promises state probabilities and diagnostic mean models.

A valid two-block D-only smoke summary simultaneously reports:

```text
Smoke estimates use a subset of design cells from one development block.
## exp05d_spectral_diagnostic · 2 blocks
```

Its JSON contains neither state probabilities nor diagnostic mean models. Generate these descriptions conditionally from the actual summarized experiments.

## 4. Verification and cluster safety

| Check | Independent result |
|---|---|
| Pytest collection | 179 tests |
| Strict read-only pytest | **131 passed in 25.09 s** |
| Filesystem-dependent tests | 48 excluded from pytest execution |
| Historical V2 replay | 143/143 exact |
| V3 development block 0 | 106/106 validated |
| V3 execution time | 36.32 s, single-threaded |
| Historical solver ledger | 32/32 exact |
| Historical slope RMSE aggregate reconciliation | 112/112 within `1.11e-16` |
| Historical menu-regret aggregates | 96/96 exact |
| Existing smoke JSON and Markdown | Both regenerated byte-identically in memory |
| Duplicate and reidentified overlapping shards | Rejected |
| Mixed producer metadata | Rejected |
| Prediction truth/mask leakage regression | Passed |
| Available local disk | 171 GiB |
| Repository modifications by this audit | None |
| Confirmation observations generated by this audit | **0** |
| Cluster jobs submitted | **0** |

The original 128 individual historical cluster shards remain unavailable. The replay and archived aggregates corroborate the supplied producer mapping, although independent per-shard provenance cannot be established.

**Blocks 32–63:** No reserved result shards were found in the inspected workspace. Existing smoke artifacts contain block 0 only. No reserved observations were generated during this audit. Historical execution elsewhere cannot be independently excluded from local evidence.

## 5. Final disposition

The scientific repairs, experimental grid, common-random-number coupling, historical solver reconciliation and original materiality counterexamples have passed independent verification.

The clean-producer requirement and remaining reservation weaknesses prevent unconditional clearance.

| Decision field | Result |
|---|---|
| `p0_count` | **1** |
| `p1_count` | **2** |
| `p2_count` | **2** |
| `new_direction_proposed` | no |
| `disagreement_status` | minor |
| `goal_achieved` | no |
| `verdict` | `needs_targeted_fix` |
| Cluster confirmation | **HOLD** |
| Phase 1 | **HOLD** |