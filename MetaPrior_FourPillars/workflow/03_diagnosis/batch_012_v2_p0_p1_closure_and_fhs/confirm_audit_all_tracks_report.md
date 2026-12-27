VERDICT: FAIL (P0=2, P1=4)

**Recommendation — Hold real-data Phase 0 and cluster launch.** Wave 3 repairs most original defects. Two blocking issues remain in development-gate integrity and competitor completeness. Confirmation custody remains sealed.

Audited commit `db8d27af`. All source paths below are relative to `MetaPrior_FourPillars/src/`.

## 1. Original findings #1–#14

| # | Severity | Status | Verification evidence |
|---|---|---|---|
| 1 | P0 | **PASS** | `metaprior_ems/shift.c:104–110,193–205`, `simulator.py:153–170`. Both engines reproduce `[3,3]` seconds. |
| 2 | P0 | **PASS** | `metaprior_ems/data_custodian.py:60–70,168,332,400,551`. Public override removed. Confirmation requests rejected. |
| 3 | P0 | **PASS** | `metaprior_ems/shift.c:377–381`, `simulator.py:563–572`. Both policy orders complete exactly two shifts with one retry. |
| 4 | P0 | **OPEN** | `metaprior_sivar/baselines.py:76–107` implements optimal-design elimination. Both inference validators still accept missing execution evidence. See P0-A. |
| 5 | P1 | **PARTIAL** | `metaprior_sivar/sivar_race.py:80–103` preserves partial online charges. Archive and truth failures still lose completed work. See P1-A. |
| 6 | P1 | **PASS** | `metaprior_sivar/metrics.py:48–93,109–118`. Full `4096 × 790` regression returns threshold `0.0`, crossed risk `50.0`. |
| 7 | P1 | **PASS** | `metaprior_ems/data_custodian.py:56–57,432–449,487,594–607`, `g0_audit.py:314–326`. September 3 cutoff and independent prefix refit verified. |
| 8 | P1 | **PASS*** | `metaprior_ems/phase0.py:185–195,304–309`, `metaprior_hedging/phase0.py:141–147`, `metaprior_sivar/protocol.py:78–96`. Fresh setup, CPU pinning, metadata and native deadlines implemented. |
| 9 | P1 | **PASS** | `metaprior_sivar/sivar_race.py:271–293`. Matched cold control retains three mean slopes and expands variance only. |
| 10 | P1 | **PASS** | `metaprior_sivar/protocol.py:33–50`, `decoder.py:219–220`. One frozen permutation with dictionary binding and digest. |
| 11 | P1 | **PASS** | `metaprior_sivar/grammar.py:317–328`. Fresh comparator per replay. All 640 regression decisions completed without false fallbacks. |
| 12 | P1 | **PASS** | `metaprior_sivar/decoder.py:24–33,58–76`, `grammar.py:195–206,287–302`. Build stream, sites, depth, replay and archive uniqueness checked. |
| 13 | P1 | **PASS** | `metaprior_sivar/decoder.py:179–236`, `metaprior_ems/g0_audit.py:145–181,184–266`. Mechanism, sign, graph, neighborhood and sensitivity controls implemented. Four optional depths charge 24,576 calls. |
| 14 | P2 | **PASS** | `metaprior_ems/simulator.py:357–388,422–429`, `shift.c:343–373`. Finite-input validation and checked allocation/index arithmetic verified. |

\* Hardware metadata is recorded. The development validators do not independently enforce equivalence with the canary hardware.

## 2. Blocking findings

### P0-A — Full development inference accepts zero-work checkpoints

**Evidence**

- `metaprior_ems/inference.py:73–103`
- `metaprior_ems/phase0.py:236–241,308–316`
- `metaprior_hedging/inference.py:61–111`
- `metaprior_hedging/phase0.py:107–116,187–188`
- `metaprior_sivar/protocol.py:99–130`

**Reproduced independently.** I constructed 80 in-memory replays using the repository's test fixtures, full development manifests, all required contrast labels, valid stress draws and gains `30 + replay_id % 3`. I set archive, online and truth calls to zero and supplied empty decisions and panel records.

| Result | EMS | Hedging |
|---|---:|---:|
| Development origins | 48 | 28 |
| Required G1 contrasts | 104 | 154 |
| Physical calls | 0 | 0 |
| Student IUT | `True` | `True` |
| Bootstrap IUT | `True` | `True` |
| Joint power | 1.0 | 1.0 |
| `stop` | **`False`** | **`False`** |

I also removed an actual `opt_design` decision from each saved synthetic checkpoint in memory and adjusted the online total. Both checkpoint validation and `verify_smoke_calls()` accepted the incomplete records.

The manifest enforces contrast labels but cannot establish execution completeness.

**Required fix:** Independently enumerate required decisions, validate budgets and stage products, reconcile archive and truth purchases, and reconstruct gains from recorded policy identities and panel risks before discarding detailed ledgers.

### P0-B — Mandatory financial white-box competitor is absent from timed G1

**Evidence:** `metaprior_hedging/g0_audit.py:294–297`, `metaprior_hedging/whitebox_controls.py:147–194`, `metaprior_sivar/phase0.py:127–137`, `metaprior_sivar/baselines.py:279–301`.

Historical full-menu enumeration runs only during G0. Timed G1 adds `TimedBatchedSAA`, which repeatedly evaluates eight proxy leaders. The required historical enumeration comparison is absent from the promotion matrix.

**Reproduced on the synthetic development origin `2011-06-20`, pinned to the saved smoke worker's CPU core.**

| Measurement | Result |
|---|---:|
| Historical enumeration | 2,048 × 21 = 43,008 calls |
| Median elapsed time including setup, six trials | 85.48 ms |
| H=4 timed allowance at B=256 | 256.99 ms |
| Historical enumeration G1 entries | **0** |

Full enumeration fits comfortably inside this measured allowance. Its omission prevents certification against the required white-box financial rival under the prebuild ruling §§5 and 6.4.

## 3. Substantive findings

| ID | Finding | Exact evidence and proof |
|---|---|---|
| **P1-A** | Research purchases lose completed calls on exceptions | `metaprior_sivar/decoder.py:68–76`, `metaprior_sivar/phase0.py:91–103`, `metaprior_ems/g0_audit.py:106–117`. Injecting four completions before a second-batch failure produced archive accounting of **4/12** and truth accounting of **4/8,196** on both tracks. |
| **P1-B** | Financial residual-risk comparator mixes incompatible units | `metaprior_hedging/whitebox_controls.py:64–81`, `menu_and_features.py:188–195`, `hedge.c:147`, `metaprior_sivar/baselines.py:132–147`. The quadratic NAV² proxy is subtracted directly from basis-point responses. On synthetic source origin 1, replay 8, zeroing only the residual offset changed fitted predictions by at most **0.00135 bp**, leaving both top-64 rankings identical. Proxy-based site selection remains functional. |
| **P1-C** | EMS G3 changes simulation streams alongside the intervention | `metaprior_ems/phase0.py:43–61,168–174`. The high-load stratum reruns the unchanged primary with a different study namespace. At synthetic `2023-01-12`, replay 1, B=128, identical support `(13,22,46,50)` returned policy **0** under the ordinary stream and **768** under high-load. Identical base-law policies also receive separate truth panels, violating within-replay pairing and caching. |
| **P1-D** | The 1998 calibration screen was reused for generator selection | `metaprior_hedging/README.md:37–40`, `g0_audit.py:98–109,368–377`. The previous generator failed at 31.52% volatility error. The repair instructions explicitly cite the replacement's already-observed favorable 1998 errors when prescribing the switch. The current filter is causal, but untouched validation and zero model-selection tuning cannot be certified. |

The documentary evidence for P1-D is in `workflow/03_diagnosis/batch_011_v2_g0_integration_and_audit/workerA_integration_report.md:9–13` and `workflow/03_diagnosis/batch_012_v2_p0_p1_closure_and_fhs/harness_p0_p1_repair.md:48–50`.

## 4. Track 2 and shared bridge verification

| Requirement | Result | Independent verification |
|---|---|---|
| EMS 2024 and Hedging 2018–2025 seal | **PASS** | Public custody and evaluator guards reject confirmation. No `allow_confirmation` parameter remains. |
| Five-session embargo | **PASS** | `metaprior_hedging/data_custodian.py:303–312` uses exactly `[s−1265:s−5]`, ending at `s−6`. |
| Hull–White FHS computation | **PASS** | `data_custodian.py:31–35,340–378`. Fixed 1% prior, `.94/.06` causal recursion, unit book-residual variance before clipping, unchanged RF, constant forward forecast. |
| Accounting conservation | **PASS** | Maximum deterministic discrepancy **5.995204332975845e−15 NAV**. C/Python discrepancy **0.0**. |
| Execution sequence | **PASS** | `metaprior_hedging/hedge.c:90–145`, `simulator.py:194–257`. Lagged RF, mandatory priority, pending-order cancellation, stop precedence, next-close execution and terminal unwind verified. |
| CRN order invariance | **PASS** | Reversing 2,048 policies and 16 scenario keys produced maximum absolute loss difference **0.0** across 32,768 calls. |
| Native bounds and finite inputs | **PASS*** | `metaprior_hedging/simulator.py:73–127` validates array shapes, basket partition, policy bounds, rates and finite inputs before dispatch. Both C99 sources passed strict syntax checking. |
| Registered competitor accounting | **PASS** | Instrumented native execution reconciled successful runs and interrupted online batches exactly. Research exception caveat P1-A applies. |
| H=4 and H=64 financial gates | **PASS** | `metaprior_hedging/inference.py:22–37,237–246`. Both budgets, fixed and timed comparisons, and respective 5/6.25 bp margins verified. |
| Sherman–Morrison design | **PASS** | `metaprior_sivar/sivar_race.py:150–185`. Initialization is \(1000I=(10^{-3}I)^{-1}\). Greedy leverage maximization is mathematically equivalent to the regularized log-det criterion. Direct solves matched all tested selections across widths 3, 4, 6, 24 and 82. |
| Immutable full execution manifest | **FAIL** | P0-A and P0-B. |
| Frozen v1 integrity | **PASS** | All four requested directories have identical Git tree hashes against `paper4-v1-or-ready-20261214`. Working-tree diff and untracked-file checks are empty. |

\* The supported Python-to-C interface enforces the hedging input contract. The exported C function at `hedge.c:168–182` trusts its caller and contains no independent dimension-product or finite-input validation.

### Instrumented call conservation

Fresh synthetic executions used the existing source-keyed native libraries. EMS exercised the full competitor roster with reduced truth panels. Hedging exercised all four additional source depths.

| Track | Decisions | Observed native calls | Recorded calls | Difference |
|---|---:|---:|---:|---:|
| EMS, complete competitor roster | 220 | 231,056 | 231,056 | **0** |
| Hedging, complete smoke replay | 253 | 616,772 | 616,772 | **0** |

The hedging replay included seven interrupted native batches and zero primary timeouts.

### Existing official Hedging G0 report

I verified the existing report against the current implementation hashes and manifest using `require_g0()`.

| Block mean | Volatility error | MAD error | 25% screen |
|---|---:|---:|---|
| 5 | 12.269861% | 5.833212% | PASS |
| 10 | 11.996693% | 5.525900% | PASS |
| 20 | 12.117333% | 5.423101% | PASS |

The stored report returns `passed=True` and `eligible_for_dev=True`. P1-D limits the interpretation of this calibration result.

## 5. Audit limits and disposition

- **84 tests passed** across the four suites. Ten filesystem-dependent tests were excluded to preserve read-only operation.
- Existing matching native libraries were loaded directly. No recompilation or sanitizer build was performed.
- No confirmation data were opened. No files were written.

**Final disposition — FAIL.** Preserve the simulator repairs, causal FHS implementation and vectorized design. Resolve both P0 findings before development launch and all four P1 findings before interpreting promotion results. Keep confirmation sealed.