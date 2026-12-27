VERDICT: FAIL (P0=4, P1=9)

**Recommendation — Hold real-data Phase 0 and cluster launch.** The primary SIVAR-Race implementation is substantially correct on successful executions. The blocking defects concern simulator fidelity, confirmation custody, physical call accounting, and the completeness of the development gate.

I inspected all 22 scoped files against the supplied ruling. All probes were read-only and used synthetic or generated inputs. No confirmation data were accessed, and no files were modified.

All paths below are relative to `MetaPrior_FourPillars/`. Ruling references use the line numbers in `Paper4_V2_Prebuild_Ruling.md`.

## P0 — Blocking findings

### 1. P0 — Shift-change rebasing corrupts the physical position of moving ambulances

**Evidence:** `src/metaprior_ems/shift.c:65–85,209–218`, `src/metaprior_ems/simulator.py:125–143,177–184`  
**Contract:** §3.2, lines 206–210.

At 08:00, both engines overwrite an in-transit vehicle's current departure point, destination and departure time with its future relocation leg. Subsequent diversion calculations operate on that future leg.

**Reproduced in the Python reference.** A vehicle starts returning from zone 1 to zone 0 at second 28,799. At second 28,800 its new home becomes zone 2. A high-priority zone-1 incident arrives at second 28,801.

| Policy | Response time |
|---|---:|
| Unchanged home | 3 seconds |
| Reassigned home | 100 seconds |

The vehicle occupies the same physical position when the incident arrives. Its ability to reverse direction disappears solely because its future home changed.

The C and Python implementations share this defect, so their parity test cannot detect it.

**Fix:** Preserve the active travel leg. Store the new home as a pending destination and initiate that leg only after arrival or diversion. Add the above deterministic regression case to both engines.

### 2. P0 — The 2024 confirmation seal has a public Boolean override

**Evidence:** `src/metaprior_ems/data_custodian.py:58–68,163–165,323–333,396–399,539–550`, `src/metaprior_ems/menu_and_features.py:333–339`, `tests/test_ems_g0.py:23–37`  
**Contract:** §3.2, line 214; §6.4, line 377.

The custodian permits callers to authorize confirmation access by supplying `allow_confirmation=True`. That capability reaches origin enumeration, downloading, loading and context construction.

The CLI pins the flag to false, and `EMSEvaluator.eval_batch()` independently rejects confirmation splits and 2024 dates at `simulator.py:355–357`. Those protections are correct. The underlying data custody remains bypassable.

The existing tests exercise only the default setting.

**Fix:** Remove the confirmation override from the development build. Introduce a separate, independently authorized confirmation entry point after the required gates pass. Test rejection through every public custody entry point, including explicit override attempts.

### 3. P0 — Completed simulator executions disappear during long-drain retries

**Evidence:** `src/metaprior_ems/simulator.py:332–350,440–461`, `src/metaprior_ems/shift.c:151–153,285–290`  
**Contract:** P0.1, §3.1 lines 198–200, §6.1 lines 307–315.

If any policy needs additional road-clock blocks, the entire policy batch restarts. Earlier policies that already completed are simulated again.

**Reproduced with the default Python engine.** Using `synthetic_mini(0)`, origin `2022-01-01`, one day containing nine severity-3 incidents in zone 0 at second 55,899, key 0:

| Policy order | Completed shifts | Partial attempts | Reported calls |
|---|---:|---:|---:|
| `[1846,175]` | 3 | 1 | 2 |
| `[175,1846]` | 2 | 1 | 2 |

Returned losses are identical after reversing the order. No additional independent observation reaches the selector. Nevertheless, the physical execution count and runtime depend on policy order, violating the requested strict accounting standard.

**Fix:** Return the first incomplete policy index from the C kernel. Preserve completed results and resume only the unfinished policy suffix after extending the road clock. Record retry work separately.

### 4. P0 — The development gate can pass an incomplete comparison battery

**Evidence:** `src/metaprior_ems/phase0.py:25–34,103–155`, `src/metaprior_ems/inference.py:85–125,163–195`, `tests/test_ems_g0.py:229–255`  
**Contract:** §5 lines 271–282, §6.3 lines 338–352, §6.4 lines 360–377.

Two defects combine here.

- The registered direct roster lacks a separately identifiable regularized optimal-design linear elimination competitor required by §5.
- Inference derives its required contrasts and origins from the first supplied checkpoint. It does not independently enforce the frozen roster, all 48 development origins, expected stress subsets or complete timeout records.

**Reproduced in memory.** Eighty records containing one populated origin, a single fabricated `G1/test` contrast with gain `30 + replay_id % 3`, an 18.75-second margin and empty timeout records produced:

```text
student_iut = True
continuous_joint_power = 1.0
stop = False
```

The same logic accepts a contrast missing from an origin consistently across all replays.

**Fix:** Define an independent, immutable protocol manifest containing the complete method, budget, access, origin and stress matrix. Validate every real checkpoint against it before computing inference. Add the missing structured competitor and retain a separately declared reduced fixture manifest.

---

## P1 — Substantive findings

### 5. P1 — Mid-batch failures erase previously completed calls

**Evidence:** `src/metaprior_sivar/sivar_race.py:56–75,99–110`, `src/metaprior_ems/simulator.py:400–411,448–461`  
**Contract:** P0.1, §6.1 line 315.

`Ledger.buy()` increments `spent` only after `eval_batch()` returns successfully. The evaluator validates individual marked days lazily.

**Reproduced.** A synthetic two-day library with a valid first day and an invalid second-day zone produced four completed calibration paths before failure. The resulting record contained:

```text
calls_charged = 0
unused_calls = 64
stages = []
fallback = ValueError invalid marked shift
```

No free observation benefited selection, but the research and deployment ledgers lost real work.

**Fix:** Validate all selected inputs before dispatch and propagate completed-path counts and elapsed time on exceptions. Record failed stages explicitly.

### 6. P1 — Weighted RU can return the wrong lower minimizing threshold

**Evidence:** `src/metaprior_sivar/metrics.py:51–64,86–90`  
**Contract:** §3.1 lines 198–200, §6.3 lines 340–347.

The weighted threshold search uses sequential `longdouble` cumulative sums and a fixed `8ε` boundary tolerance. At full truth-panel sizes, accumulated error can exceed that tolerance.

**Reproduced on the installed NumPy 2.2.6.**

```python
n = 4096 * 790
a = np.zeros(n)
a[:n // 20] = 100.
b = np.zeros(n)
w = np.full(n, 1 / 790)
```

| Quantity | Required | Observed |
|---|---:|---:|
| A-panel CVaR | 100 | 100 |
| A-panel lower minimizer | 0 | 100 |
| Average within-panel risk | 50 | 50 |
| Crossed risk | 50 | ≈100 |

This changes the conservative gain by **50 seconds** in this constructed case. Its frequency on real EMS panels remains unknown.

**Fix:** Recompute the boundary-adjacent cumulative masses using compensated or grouped high-precision summation. Resolve ambiguous equal-mass boundaries using the known trace denominators. Add full-size weighted boundary tests.

### 7. P1 — Early Q4 validation does not satisfy a universal 28-day as-of rule

**Evidence:** `src/metaprior_ems/data_custodian.py:166–173,211–228,568–579`, `src/metaprior_ems/g0_audit.py:142–157,214–225`  
**Contract:** §3.2 lines 207, 214 and 222.

Demand libraries correctly impose the release lag. Geometry, service parameters, workload, fleet and feature reference are fitted through September 30, 2021, and reused throughout Q4 validation.

For October 1, the permitted 28-day cutoff is September 3. Consequently, September 4–30 can influence that validation forecast through the fitted model.

The ruling also explicitly proposes Q1–Q3 fitting followed by Q4 validation, creating an ambiguity for these first 27 dates. I found no corresponding leakage into the scheduled 2022 source or 2023 development origins.

**Fix:** Resolve the validation convention before G0. For strict as-of compliance, fit through September 3 or roll the affected validation fits. Extend the prefix test to reconstruct fitted inputs rather than truncating only `days` after fitting.

### 8. P1 — Clock measurements are reused across nominally independent replays

**Evidence:** `src/metaprior_ems/phase0.py:125–137,195–206,215–232,309–313`, `scripts/run_ems_phase0.py:17–18`, `src/metaprior_sivar/sivar_race.py:52–72`  
**Contract:** §6.2 line 330, §6.3 line 339.

Each worker measures target setup once and reuses that duration over all assigned replays. A single setup measurement exceeding the canary cap can therefore force all five replays assigned to that worker in an 80-replay, 16-shard deployment into the same timeout outcome.

The runner limits BLAS threads but does not establish or record the required CPU pinning, node class and compiler conditions.

Furthermore, `shift.c:146,196,225` uses `timeout` for simulated reserve expiration. Host-wall deadlines are checked outside complete evaluator batches. A long batch can overrun substantially before incumbent fallback.

**Fix:** Measure common setup per origin and replay, or freeze it explicitly as a conditioned input. Record matched hardware and execution settings. Add deadline-aware progress checks with partial-work accounting.

### 9. P1 — The G2 cold comparison also changes the mean model

**Evidence:** `src/metaprior_sivar/sivar_race.py:206–220`, `src/metaprior_sivar/baselines.py:151–152`, `src/metaprior_ems/phase0.py:146`  
**Contract:** §6.1 line 315, §6.4 line 365.

At 256 calls, the primary mean model uses the standardized proxy and two anchors. The full-feature cold method uses the proxy and every retained feature for the mean as well as expanding the variance model.

On the synthetic EMS menu, this changes the mean fit from three slopes to 88 slopes with only 16 calibration sites.

This confounds attribution of the G2 contrast to transferred variance support.

**Fix:** Add a matched cold control keeping the primary mean design unchanged and expanding the variance basis. Retain the existing full-mean/full-variance method as a separate strong competitor.

### 10. P1 — The G3 support permutation changes across replays

**Evidence:** `src/metaprior_ems/phase0.py:41–52,56–65`  
**Contract:** §6.4 line 373.

The permutation RNG includes `replay` in its key. With a fixed 87-column dictionary and support `(0,1,2,3)`, the first two replay mappings are:

```text
Replay 0    (3, 70, 9, 61)
Replay 1    (71, 70, 52, 4)
```

The ruling specifies a fixed seeded permutation. The current implementation averages over randomized interventions.

**Fix:** Generate one permutation against the frozen feature IDs in G0, store its mapping and digest, and apply it to each independently acquired support.

### 11. P1 — Recursive Gate reuses a stateful direct comparator across replays

**Evidence:** `src/metaprior_sivar/grammar.py:280–293`, `src/metaprior_sivar/baselines.py:214–222`, `src/metaprior_sivar/sivar_race.py:104–110`  
**Contract:** §7 lines 386–388.

`RecursiveR1Grammar.gate()` reuses the supplied `direct` object across all 80 replays.

With `PersistentDirect`, the first replay leaves `previous` at its final Gate origin. Every origin in subsequent replays fails the chronological-order guard and silently falls back to the incumbent.

**Reproduced:** Eight successful 256-call decisions in replay zero, followed by eight zero-call fallbacks in replay one. Over the full battery this would affect **632 of 640** decisions.

**Fix:** Supply a comparator factory and instantiate fresh direct state per replay. Retain and audit all Gate fallback records.

### 12. P1 — Recursive Build archive independence is unenforced

**Evidence:** `src/metaprior_sivar/decoder.py:21–25,41–59`, `src/metaprior_sivar/grammar.py:183–217,262–278`  
**Contract:** §7 lines 381, 385–388.

`SourceTask` carries no acquisition stream or replay provenance. `seal()` accepts an externally asserted replay ID, while Gate checks archive fingerprints only within a replay.

I sealed the same 4,096-call Build archive under replay IDs 0 and 1. Both seals succeeded, claimed 4,096 archive calls each and retained identical archive fingerprints.

The normal proposal path does avoid reading Gate contexts. The defect concerns independent acquisition and cost verification.

**Fix:** Bind each archive to its study, track, replay, depth and scenario-key provenance. Require dedicated R1 acquisition streams and verify the binding at seal and Gate.

### 13. P1 — Mandatory mechanism and validation controls are incomplete

**Evidence:** `src/metaprior_ems/phase0.py:41–53,139–155,209–225`, `src/metaprior_ems/g0_audit.py:238–272`, `src/metaprior_sivar/decoder.py:115–160`  
**Contract:** §3.2 lines 208–211, §3.3 lines 218–224, §5 lines 279–280, §6.4 lines 367–369.

The inspected execution paths do not implement the complete prescribed battery.

| Required control | Status |
|---|---|
| Joint mean/variance archive selector | Missing |
| Frozen-sign and no-protection controls | Missing |
| Independent source sign replication diagnostics | Missing |
| Source-depth comparisons at 2, 4, 16 and 32 | Decoder supports them, runner does not execute them |
| Degree-matched rewiring and restricted-neighborhood evaluation | Missing |
| Full fleet/offload validation sensitivity battery | Incomplete |

The global-scale alias is handled correctly. It is appropriately identified as equivalent to the unnormalized ranking.

**Fix:** Register the missing configurations, distinguish required promotion comparisons from secondary mechanism claims, and include their actual acquisition and evaluation costs in the research ledger.

---

## P2 — C99 robustness and cluster feasibility

### 14. P2 — Native memory management is reasonable, but malformed numerical inputs remain insufficiently guarded

**Evidence:** `src/metaprior_ems/shift.c:126–153,275–290`, `src/metaprior_ems/simulator.py:375–386,425–448`.

The C99 syntax check passed. All five workspace allocations reach their corresponding `free()` operations, including allocation failure and road-clock extension. The event heap maintains at most one pending event per occupied unit.

I found **no demonstrated ordinary-scale memory leak, array overrun or integer overflow** in the supported EMS execution path.

Two defensive gaps remain:

- Several indexing expressions use signed `int` products without explicit dimension bounds.
- Service probabilities and some numerical model inputs lack comprehensive finite-value checks.

Replacing both transport probabilities with NaN produced finite patient losses and zero transports in eight synthetic shifts. Invalid probabilities silently disable transport.

**Fix:** Validate all service distributions, probabilities, recovery times and road multipliers before native dispatch. Use checked `size_t` arithmetic for allocations and indexing.

### 15. P2 — The existing resource projection cannot establish node001–node006 readiness

**Evidence:** `src/metaprior_ems/g0_audit.py:61–116,242–271`, `src/metaprior_ems/phase0.py:247–252,296–328`, `src/metaprior_sivar/metrics.py:12–25,58–64`.

Using the existing G0 assumptions of 20 distinct decisions per origin, 156 stress cases and two distinct stress outputs:

| Workload | 16 replays | 80 replays |
|---|---:|---:|
| Archive calls | 98,304 | 491,520 |
| Fixed online calls | 147,062,784 | 735,313,920 |
| Truth calls | 166,723,584 | 833,617,920 |
| Ordinary-delay calls | 20,447,232 | 102,236,160 |
| **Total before timed work and retries** | **334,331,904** | **1,671,659,520** |
| CPU hours at an illustrative 1,000 calls/s | 92.87 | 464.35 |
| Ideal elapsed hours with 16 workers | 5.80 | 29.02 |

These are conditional workload calculations. Actual compiler throughput, effective concurrency and node resources were not measured.

**RAM.** With 500 high-priority patients per trace, two-policy A/B panels and the flattened arrays require approximately 156 MiB per worker before sorting temporaries, model data, Python objects and other allocations.

**Disk.** The implementation streams truth summaries and writes JSON checkpoints. The hypothetical 6.68 TB uncompressed truth payload at 80 replays is not the expected checkpoint disk footprint. Actual checkpoint size and peak resident memory remain unmeasured.

**Fix:** Run the source-only canary under the intended node configuration after addressing the blocking defects. Measure peak RSS, checkpoint bytes, retry frequency, throughput by batch size and timed-method costs. Freeze a capacity decision before launching development.

## Verified compliance

### Call conservation

I independently checked **148 fixed-budget mock configurations** using 2,048-policy menus, including all registered direct entrants, persistent learning, primary budgets, the two 256-call ablations and all six advance horizons. Every successful configuration charged exactly the observed policy–scenario product.

| Algorithm | Successful call accounting |
|---|---|
| `SIVARRace` | PASS — 64/128/256 |
| `DirectSAA` | PASS |
| `TopProxyDirectRace` | PASS |
| `IncumbentNeighborDuel` | PASS |
| `NominalSeededResidualRiskRace` | PASS — all registered fractions and horizons |
| `ColdFullFeatureScreenDuel` | PASS — G2 matching caveat |
| `ColdDSPBO_CVaR` | PASS |
| `StaticOneShotSurrogate` | PASS — 16 × 16 |
| `SingleDuel96` | PASS — 16 × 4 + 2 × 96 |
| `PersistentDirect` | PASS — fresh replay state required |
| `TimedBatchedSAA` | PASS — observed completed batches accounted |
| `TimedDirect` | PASS — observed completed batches accounted |
| `RecursiveR1Grammar` | CONDITIONAL — Build arithmetic passes, Gate defects remain |

No independent free calibration, validation or truth-panel observation was found on the normal successful selection paths. Findings 3 and 5 prevent an unconditional conservation certificate.

### Statistical and protocol checks

| Requirement | Result | Evidence |
|---|---|---|
| Exact primary stage allocations and support caps | PASS | `sivar_race.py:22–23,186–228` |
| Greedy log-determinant with `1e-3 I` | PASS | `sivar_race.py:113–132` |
| Ridge `.1`, unpenalized intercept | PASS | `sivar_race.py:135–154` |
| Fixed `q=2`, nonnegative variance clamp | PASS | `sivar_race.py:182–184,219–221` |
| Protected incumbent, fresh panels, incumbent ties | PASS | `sivar_race.py:77–91` |
| Tagged scalar calibration and exogenous all-patient weights | PASS | `simulator.py:412–458` |
| Split-half projection, RMS, zero denominators, deterministic ranking | PASS | `decoder.py:12–18,36–38,74–105` |
| Top-64 proxy and diverse completion | PASS | `baselines.py:76–91` |
| Scenario-group cross-fitting and weighted ES pseudo-response | PASS | `baselines.py:94–114` |
| Direct horizon pricing | PASS | `baselines.py:16–22` |
| Build-only proposal generation and expanding folds | PASS | `grammar.py:76–140,200–246` |
| Four grammar operators and expansion caps | PASS | `grammar.py:27–39,161–180` |
| Independent replay truth namespaces | PASS | `g0_audit.py:97–116`, `streams.py:11–25` |

The truth-stream audit additionally generated 157,286,400 development keys across the five study namespaces, 80 replays, 48 origins and both panels. No within-origin duplicate keys were found across replay or panel namespaces.

### Verification limits

- All **11 core tests passed**.
- **10 EMS tests passed** with the Python reference forced in memory. Three filesystem-dependent tests were excluded to preserve read-only operation.
- The C99 source passed GCC syntax checking. Native runtime parity and sanitizer coverage remain unverified in this read-only audit.
- No 2024 confirmation inputs were opened.

**Final disposition:** Retain the static architecture and its primary allocation. Correct the four blocking findings before real G0 or development execution, resolve the substantive statistical and timing defects before interpreting G1–G3, and keep R1 sealed until its independent acquisition and Gate accounting are enforceable.