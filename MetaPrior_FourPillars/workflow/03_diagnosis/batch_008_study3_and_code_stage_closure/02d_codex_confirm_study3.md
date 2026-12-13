# Round 8 Part B — Independent confirmation audit

**HOLD the official cluster execution.** Five P0 findings and all five P1 findings are cleared. One material numerical certification defect remains under P0-6.

Audited commit `92410a71f594647be72bc62bdd25d703ef2e1ec1` against the supplied freeze manifest and original audit.

- **137 tests passed in 25.21 seconds**
- **Zero official draws evaluated**
- Zero repository modifications
- Zero frozen-package imports

## 1. Remaining release blocker

### P0-6 — Incorrect infinite-horizon economic bounds

[summary.py:192](src/metaprior_study3/summary.py#L192) evaluates the analytical direct upper bound using:

```python
L * f_cdf_dec(df) / 2
```

At \(L=2,C=32\), this is mathematically equal to \(e=F_{15,15}(e^{-0.8})\). Intermediate rounding at 80-digit precision introduces an error of exactly `-2E-81`.

Consequently, the analytical upper gain excludes zero. The sign-dependent calculation in [summary.py:326–329](src/metaprior_study3/summary.py#L326) amplifies this error into incorrect infinite-horizon conclusions.

I reproduced the defect using:

```python
sm._delayed(
    sm._advance(2, math.inf, Decimal("0.9"), 48, {}),
    math.inf,
)
```

| Published upper endpoint | Actual | Required |
|---|---:|---:|
| Gain `G` | `-2e-81` | 0 |
| Price ceiling | −∞ | 0 |
| Net value | −∞ | −1 |
| Sunk net value | −∞ | 0 |

**Scope:** All 60 delayed two-group rows have incorrect gain upper bounds, including 10 materially incorrect infinite-horizon rows. This violates the preregistered economic propagation and outward rounding requirements at [lines 85](docs/study3_preregistration.md#L85), [154](docs/study3_preregistration.md#L154) and [160](docs/study3_preregistration.md#L160).

An in-memory verification established that the following equivalent evaluation order corrects all 190 affected endpoints:

```python
(Decimal(L) / 2) * f_cdf_dec(df)
```

No other summary fields changed in that comparison. The repository remains untouched.

## 2. Complete clearance matrix

| Finding | Status | Independent evidence |
|---|---|---|
| P0-1 | PASS | Five-field addressing confirmed. All 27,139,584 address hashes across three full namespaces had distinct first 64 bits. Draft exposure disclosed. |
| P0-2 | PASS | Both production entry points rejected missing manifests, dirty Git, incorrect revisions, versions, hashes, shard counts and unauthorized hosts before evaluation. |
| P0-3 | PASS | Synthetic 32-shard replay validated all 33 receipts. Rejected missing manifest, `abcd`, wrong versions and substituted provenance. |
| P0-4 | PASS | Exclusive atomic reservation, exception retention, abrupt interruption retention and retry prevention verified for both evaluators. |
| P0-5 | PASS | Exact rechecksummed `failed_draws=256, failure="test error"` mutation rejected by replay and `--verify-only`. |
| P0-6 | **FAIL** | Original crossing regression repaired. Analytical economic upper bounds remain incorrectly rounded. |
| P1-1 | PASS | All three menu policies returned group 0 in scalar and batched implementations. Posterior and probability spreads were exactly `0.0`. |
| P1-2 | PASS | Disclosure accurately qualifies Python closure isolation. Behavioral isolation tests pass. |
| P1-3 | PASS | Explicit `--smoke` or `--manifest` required. |
| P1-4 | PASS | Weak payback 10, strict payback 11. |
| P1-5 | PASS | Zero-based indexing documented and literal alternating scales verified. |

## 3. Continuous crossing regression

The originally reported counterexample is repaired.

| Quantity | Reproduced result |
|---|---|
| Working precision | 80 decimal digits |
| Errors | 7860 / 16384 |
| Input ρ | `0.06843509085574635` |
| Conservative materiality excess | `-1.69432935582714e-21` |
| Published gain cutoff | `0.06843509085574637` |
| Decision | **`unresolved`** |

Independent high-precision comparisons also passed all 98,310 continuous crossing sets and 491,550 registered-grid decisions using synthetic counts.

## 4. Frozen manifest verification

The supplied [freeze manifest](workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_freeze_manifest.json) passed `read_record`, exact schema validation and independent recomputation from the pinned Git blobs.

| Field | Verified value |
|---|---|
| Git commit | `92410a71f594647be72bc62bdd25d703ef2e1ec1` |
| Git dirty | `false` |
| Python | `3.10.14` |
| NumPy | `2.2.6` |
| SciPy | `1.15.3` |
| Shards | 32 × 512 draws |
| Approved hosts | `node001`–`node006` |
| Stochastic family | 29 risks |
| Decoder draws | 256 per archive size |

All four canonical SHA-256 values matched exactly.

```text
protocol_sha256
7343ee428fee5b50ec65966ad396efae1229393da4a50069aa4ed5baf8d37424

study3_producer_digest
15b14845226b69ad470b77c4548238c2c9bddd7798dfc7b631e8128f86a8c322

run_manifest_sha256
09fd7e1b94535d2b072fbe179232ee3c1caf2bc726117e9d7f633375ca0047ae

freeze_manifest_sha256
19776e802073f5a9f192fbfc187c0d74d3134f53542d036dcf8e1594ed9c4522
```

The current reviewer checkout contains pre-existing workflow changes and runs Python 3.10.12. Both official production paths correctly rejected its dirty provenance. The manifest remains an independently trusted external input.

## 5. Frozen-package integrity

Both complete digests match the original audit verbatim.

```text
metaprior_var.shards.source_digest()
320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972

metaprior_mmlib.dev_gate.producer_digest()
92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce
```

AST and fresh-process runtime inspection found zero frozen-package imports from Study 3.

## 6. Disposition

Correct the two-group analytical rounding defect, add regression coverage for exact-zero gain and infinite-horizon endpoints, then commit and regenerate the independently approved freeze manifest. The producer digest necessarily changes with this correction.

**The single official cluster execution is not authorized.**

VERDICT: FAIL (P0=1)