# Round 8 Part B — Independent hostile audit

**Recommendation: HOLD the official cluster execution.** I found six P0 defects affecting pre-run isolation, provenance, failure accounting, replay integrity and continuous crossing certification.

The five implemented policies otherwise satisfy the observation model and control specifications. I found no actual target-history pooling or hidden-state use by those policies.

## 1. Audit execution

| Check | Result |
|---|---|
| Requested pytest suite | **63 passed in 25.26 s** |
| Frozen-package imports | PASS — zero |
| Phase-0.5 digest | PASS |
| MMLIB producer digest | PASS |
| Protocol constants and stochastic family | PASS |
| Registered-grid materiality decisions | PASS |
| Continuous strict crossing certification | **FAIL** |
| Pre-run isolation and provenance | **FAIL** |
| Decoder failure accounting and replay | **FAIL** |

I executed `pytest -p no:cacheprovider -q tests/test_study3.py` with the checkout mounted read-only, networking disabled, bytecode disabled and disposable in-memory temporary storage for pytest fixtures. No repository files were modified. No official cluster execution was launched.

## 2. P0 defects

### P0-1. Local smoke tests expose official seeded outcomes before freeze

**Locations:** `protocol.py:51–65`, `runner.py:281–311,328–333`, `tests/test_study3.py:246–270,369–376`.

Smoke mode changes the draw count without changing the random address.

I instrumented the runner without executing its evaluators and obtained:

| Mode | Cell | Draw range |
|---|---|---|
| Smoke | `L8_C800` | `[0,32)` |
| Official shard 0 of 32 | `L8_C800` | `[0,512)` |

The same overlap applies to every stochastic risk. Consequently, the wiring suite generates the first **928 official policy outcomes** across the 29 risks. The decoder fixture also uses all 512 official decoder addresses.

This compromises the pre-outcome separation required by R7 §15.4. I found no evidence of adaptive use of these outcomes.

**Required fix:** Give smoke and test fixtures separate, immutable random namespaces. Bind decoder records to execution mode and reject testing records during official replay. Preserve the prescribed official schedule and disclose the existing overlap. Do not selectively replace draws.

### P0-2. Official execution accepts an unreleasable producer

**Locations:** `runner.py:253–278,302–311,328–333,413–415`, `scripts/run_study3.py:25–37`.

The current producer reports:

```text
git_commit = a550d081348aa40a641a5eb7cf53deb3b7d67baf
git_dirty  = True
```

The Study 3 files are currently untracked.

With both evaluators replaced by in-memory sentinels, I confirmed that the official shard and decoder paths reach evaluation under this dirty provenance. Official replay subsequently requires clean provenance.

The single authorized execution could therefore consume its seeded outcomes and produce records that cannot be released.

**Required fix:** Validate the clean frozen revision, producer digest, dependencies, execution mode and approved cluster environment before either official evaluator opens a draw. Keep local smoke execution explicitly separate.

### P0-3. Replay accepts a self-asserted production manifest

**Locations:** `runner.py:248–250,281–288,408–428`.

Replay obtains the revision and dependency versions from the first shard, then reconstructs the expected run manifest from those same fields. Only the study ID, protocol hash and producer digest are independently matched.

I exercised the official replay branch with a full-size synthetic record, substituting synthetic truth to isolate provenance validation. The following metadata was accepted:

```text
git_commit     = abcd
git_dirty      = False
python_version = unverified
numpy_version  = unverified
scipy_version  = unverified
```

The synthetic manifest passed despite the actual checkout having different provenance.

The existing checksum establishes internal consistency. It cannot establish that the inputs belong to the independently frozen execution.

**Required fix:** Persist an independently approved pre-outcome manifest and require its exact digest at production and replay. Bind the full revision, dependency identities, shard plan and decision constants. Preserve an independently anchored receipt for collected records.

### P0-4. Decoder failures disappear from the evidence

**Location:** `runner.py:302–334`.

An injected evaluation exception produced different behavior:

| Evaluator | Failure record retained |
|---|---|
| `run_shard` | Yes |
| `run_code_check` | **No** |

`run_code_check()` evaluates `decoder_check()` before writing its record. An exception leaves no attempt record, allowing an unaccounted retry.

This violates R7 §15.5 and preregistration line 176.

**Required fix:** Reserve an immutable attempt record before decoder evaluation. Persist failure status and completed draw information on exceptions. Reject incomplete attempts during release replay. Apply equivalent interruption accounting to shard jobs.

### P0-5. Decoder tampering survives `--verify-only`

**Locations:** `runner.py:359–365,430–435`.

This is a reproduced replay loophole.

I added the following fields to an otherwise valid synthetic decoder record and refreshed its checksum:

```json
{
  "failed_draws": 256,
  "failure": "test error"
}
```

Both saved reports remained unchanged. The existing `--verify-only` implementation still succeeded and reported zero failed draws.

The cause is `_read_check()` projecting the input onto three selected fields. Replay then hashes that reduced representation, discarding the additional failure information.

I separately confirmed that changing one byte in either saved report correctly triggers rejection.

**Required fix:** Validate an exact decoder success schema, require zero failures, reject contradictory and unexpected fields, and retain the digest of the complete validated source record. Add this exact tampering regression.

### P0-6. Binary64 arithmetic can invalidate strict continuous crossing claims

**Locations:** `summary.py:15,25–29,40–67,186–191`.

The \(M=48\) archive uncertainty is real:

\[
U_{48}\approx1.593212569451\times10^{-19}.
\]

At \(L=128,\rho=1\), the transfer width is approximately \(6.8562\times10^{-20}\). Both binary64 endpoints collapse to the same value.

I independently checked **491,550 combinations** covering every possible minimum stochastic error count, all simulated group sizes, both archive sizes and every registered inheritance value. No registered-grid materiality decision changed. The closest materiality boundary was approximately \(3.2641\times10^{-7}\) away.

However, the preregistration also requires continuous strict thresholds. I reproduced an incorrect continuous decision using synthetic counts.

| Parameter | Value |
|---|---:|
| \(L,M,H,C\) | \(32,48,64,224\) |
| Minimum stochastic errors | 7,860 / 16,384 |
| Input \(\rho\) | `0.06843509085574635` |
| Reported gain threshold | `0.06843509085574628` |
| High-precision conservative threshold | `0.0684350908557463527601172041` |
| Implemented decision | `material_gain` |
| Correct conservative decision | `unresolved` |

At the exact binary64 input value, the optimistic materiality excess is positive, while the conservative excess is approximately \(-1.69\times10^{-21}\).

`Decimal(str(x))` cannot recover precision already lost in transfer endpoints and direct bounds.

**Required fix:** Compute the analytical constants, Hoeffding width, transfer endpoints and crossing thresholds with sufficient guard precision. Use conservative outward rounding for published bounds and preserve strict comparisons before display rounding. Add the demonstrated regression.

This defect affects literal continuous certification. It does not invalidate the registered primary-grid decision.

## 3. P1 findings

| Location | Finding and correction |
|---|---|
| `controls.py:104–109,248–252` | Identical histories can accumulate unequal floating-point likelihoods. With \(L=8,C=224\), natural order and every response equal to 3, both implementations return group 5 instead of the exact tie winner 0. The probability difference reaches \(1.4211\times10^{-14}\). Use shared likelihood offsets and per-group sufficient statistics. |
| `controls.py:26–96`, `runner.py:89–111`, `tests/test_study3.py:169–170` | Closures retain truth and noise, and batched policies receive response vectors. The fixed policies respect isolation, but the interface cannot enforce it against arbitrary Python policy code. Qualify the disclosure guarantee and strengthen behavioral tests. |
| `scripts/summarize_study3.py:26` | Default verification silently switches to smoke mode when a smoke shard exists. Output is labeled correctly, but an automated release gate checking only the exit status could accept smoke results. Require explicit `--smoke`. |
| `summary.py:194–205` | Decimal payback ties can suffer subtraction rounding. For example, direct `0.3` and transfer `0.2` produce weak payback 11 rather than 10. Registered economics passed independent checks. Use guarded arithmetic for integer boundaries. |
| `docs/study3_preregistration.md:160`, `runner.py:142–143`, `tests/test_study3.py:289–290` | Source indexing starts at zero, producing \(e^{0.5},e^{-0.5},\ldots\). R7 leaves the origin unspecified. Document \(s=0,\ldots,M-1\) and test literal first values. The invariant MAP removes the scale convention mathematically. |

**P2:** No material cosmetic findings.

## 4. Mandatory checks that passed

### Frozen-package isolation

Both requested digests matched exactly.

```text
metaprior_var.shards.source_digest()
320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972

metaprior_mmlib.dev_gate.producer_digest()
92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce
```

AST inspection and fresh-process import inspection found zero legacy-package imports.

The audited Study 3 fingerprints are:

```text
protocol_sha256
0a39a9f5f5985a46c9348af0141166d9bf2d3934f3be82d18e1df60d1db01db8

study3_producer_digest
2dd03ea0306e50a9d44e8c9a656d30e415da35b03342e849753824a356d731bb
```

These identify the current dirty snapshot. They are not a clean release freeze.

### Protocol and inference

- All specified constants, archive sizes, grids and capacities match.
- Exactly 27 stochastic menu risks and two cube risks are registered.
- The primary is correctly fixed at \((128,64,0.9)\).
- The exact matched control is included throughout. The unrestricted sensitivity contains all six controls.
- The simultaneous Hoeffding half-width is `0.014674378368306725`.
- Clipping and the separate endpoint minima are correct.
- The complete official family requires 163,053,568 direct simulator calls.

### Philox, menu geometry and leakage

Independent comparisons of 9,600 Philox blocks confirmed scalar and vector addressing, including nonzero starts and counter carry across \(2^{64}\).

The singleton relabeling is correct. Writing \(g_0,h_0\) for the original permutations,

\[
h'=g_0^{-1}\circ h_0,\qquad g'(j)=j.
\]

Consequently,

\[
g_0(j)=h_0(k)\iff j=h'(k).
\]

The composition remains uniform and independent of the separately keyed target pair. `_truth`, `_replay_truth`, `characters`, `query_cube` and `regret` agree.

Delayed execution constructs the analytical archive bounds before generating the partition, menu and target truth. The observed implementation follows the stipulated timing order.

### Control mathematics

The Gaussian likelihoods, sign orientation, posterior normalization, low-variance probabilities, untested-group eligibility, adaptive count tie-break, finalist allocation and greedy character realization are correct.

Independent synthetic comparisons covering 1,080 menu and 90 cube cases found matching scalar and batched action traces and choices, including odd budgets and truncated rounds.

Greedy tie coins are indexed by query step and physical pair. No unintended sequential consumption or consumption-dependent stream shift was found.

### Economics and analytical verification

All 240 analytical advance rows and 240 delayed rows passed independent checks of capacities, risk bounds, signed infinite-horizon limits, payback and pricing.

| Analytical quantity | Verified value |
|---|---:|
| Matched two-group risk \(e\) | 0.066248522589 |
| One-use direct upper bound | 0.003960497781 |
| Archive genie lower bound | 0.021078492360 |
| \(H=256\) menu lower bound | 0.183593750000 |
| \(H=256\) cube lower bound | 0.098812562083 |
| Four-use delayed net lower bound | 0.219380909645 |

For \(L=2\), zero slope and exact matched equivalence are correctly distinguished from the optimal direct frontier. The `unresolved` decision compares the two equivalent fixed procedures. Extra direct capacity can still improve upon \(e\).

The archive invariant MAP uses the correct whole-task polarity mixture and Gamma variance law. All 30 exact rational Lemma 4 scores were independently reproduced.

| Replicate law | Budget 64 | Budget 128 | Budget 256 |
|---|---:|---:|---:|
| Gaussian | 8 | 8 | 16 |
| Standardized Laplace | 4 | 8 | 8 |

The source-only manifest is correctly ignored when Git exists, and stale producer digests are rejected when Git is absent.

## 5. Test-suite quality

The 63 passing tests provide substantial behavioral coverage. The hand-enumerated likelihood checks, malformed-menu rejection, poisoned unqueried draws, truncated allocations, cross-deployment perturbations and replay mutations are meaningful.

Several assertions remain insufficiently independent:

- Lines 169–170 check attribute names without establishing complete information isolation.
- Lines 289–290 reproduce the scale-index expression directly.
- Lines 317–335 use tolerances too large to resolve the \(M=48\) transfer width.
- Lines 338–361 test binary64 crossing approximations without independently resolving conservative endpoint rounding.
- Lines 422–466 omit coherent first-shard provenance substitution and decoder failure-field tampering.
- Lines 493–505 exercise shard failure retention only.

The passing suite therefore cannot establish release readiness.

**Disposition:** Correct the six P0 defects, add their regression tests, independently freeze the corrected producer and execution manifest, and repeat the read-only audit before authorizing the single official run.

VERDICT: FAIL (P0=6)