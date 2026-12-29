# Independent forensic re-audit — v2.2 development and confirmation

**Verdict — NEEDS_FIX**

I cannot certify `P0_COUNT: 0`. Two original P0 findings remain partially unresolved. All seven original P1 findings are resolved for their reported failure modes. One requested P2 finding retains a reproducible regression.

**Recommendation — Keep sealed confirmation locked.**

## 1. Audit scope

| Item | Verified result |
|---|---|
| Branch | `paper8/archive-subspace-is` |
| Current HEAD | `79d3f8627c6a11977bf9de647f0201ba45c106fd` |
| Previous audited revision | `ce3fbee3` |
| Requested findings inspected | 13/13 |
| Python | 3.10.12 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| Files modified | **Zero** |
| IEEE-300 opened | **Zero** |
| Real KF49 ZIP opened | **Zero** |

I read both audit reports, both amended manifests and the implementation changes. I treated the amended frozen manifests as authoritative.

All source locations below are relative to `ArchiveSubspaceIS/`.

## 2. Remaining P0 blockers

### P0-01 — Incomplete validation of promotion evidence

**Status — PARTIALLY RESOLVED**

Relevant locations:

- `src/archive_subspace_is/benchmarks/confirmation_domains.py:148–181,213–273`
- `scripts/run_phase2_v22_study.py:1595–1615,1740–1746,1830–1847`
- `tests/test_confirmation_protocol.py:28–47,430–450`

The repair correctly adds manifest pins, individual gate flags, predictor digest matching, feature validation, rehearsal checks and reservation verification.

However, `_promotion_evidence()` still trusts the declared scorecard without establishing consistency with the underlying scientific evidence. It also accepts incomplete batch and shard provenance.

#### Independently reproduced

| Synthetic evidence | Development evaluation | Confirmation evidence validation |
|---|---|---|
| Repository unlock fixture | `full_dev_design=False`, `all_passed=False` | Accepted |
| Initially passing evidence with IEEE-118 G2 subsequently set to exactly `2.0` | Recomputed G2 fails | Accepted |
| Same contradictory evidence with an internally consistent batch identity and 96 synthetic shard digests | Recomputed G2 fails | Accepted |

The last check establishes that adding the missing digest fields alone would leave the inconsistency unresolved.

I also verified that the development reducer accepts an isolated change to the stored scorecard when the recorded artifact digests remain unchanged.

These checks used in-memory synthetic evidence. No real reservation was created and no sealed loader was executed.

**Required correction:** Recompute the registered promotion scorecard from complete development evidence before authorization. Validate the full configuration, batch identity, source provenance, prepared-bank identities, shard evidence and predictor export together. Reject contradictory or incomplete records.

### P0-02 — Infrastructure-only retry restriction remains unenforced

**Status — PARTIALLY RESOLVED**

Relevant locations:

- `scripts/run_sealed_confirmation.py:79–89,846–936`
- `workflow/02_plan/protocol_manifest_confirm_v1.json:20–23`

The canonical registry, release binding, lifecycle tracking and permanent completion lock are correctly implemented. Relocating the release within the same project no longer creates an independent reservation.

The remaining defect concerns retry classification.

The manifest permits retries **only for documented scheduler or node crashes**. The implementation accepts any nonempty incident description for eligible unfinished stages.

I independently exercised the stage lifecycle with an isolated in-memory registry.

| Event | Observed behavior |
|---|---|
| Synthetic non-infrastructure `ValueError` during preparation | Stage remains pending |
| Recorded infrastructure incidents | None |
| Retry with a one-character incident description | Stage re-entered |

The exception handler at lines 921–927 records certain operating-system failures. Other failures leave a pending stage that remains retryable.

The completed-run lock passed its regression checks. The unresolved issue is authorization to repeat unfinished work following a known non-infrastructure failure.

**Required correction:** Distinguish terminal validation and scientific failures from recoverable infrastructure interruptions. Require documented infrastructure evidence before resuming an interrupted stage, including externally terminated jobs.

## 3. Finding-by-finding closure matrix

| Finding | Status | Current source evidence |
|---|---|---|
| P0-01 | **OPEN** | `confirmation_domains.py:148–181,213–273` — contradictory promotion evidence accepted |
| P0-02 | **OPEN** | `run_sealed_confirmation.py:864–936` — retry classification incomplete |
| P0-03 | **PASS** | `confirmation_domains.py:486–546,557–576` — numerical gap exclusion complies with amended policy |
| P1-01 | **PASS** | `run_phase2_v22_study.py:1435–1447` — strict IEEE G2 threshold |
| P1-02 | **PASS** | `run_phase2_v22_study.py:247–259,582–607,1786–1795` — benchmark and input provenance |
| P1-03 | **PASS** | `run_phase2_v22_study.py:1819–1847` — shard and predictor digest enforcement |
| P1-04 | **PASS** | `confirmation_domains.py:184–228` — registered rehearsal requirements enforced |
| P1-05 | **PASS** | `confirmation_domains.py:377–403` — volatility-weighted generator ranking |
| P1-06 | **PASS** | `confirmation_domains.py:292–365,437–460` — cost schema, reactances, reference bus and connectivity |
| P1-07 | **PASS** | `run_phase2_v22_study.py:126–143`; `confirmation_domains.py:61–67,565–576` — pre-open guards at both audited entry points |
| P2-01 | **PARTIAL** | `confirmation_domains.py:512–553` — residual CSV validation defects |
| P2-03 | **PASS** | `run_phase2_v22_study.py:157–162,998,1053,1627` — registered percentile conventions |
| P2-04 | **PASS** | `run_phase2_v22_study.py:316–334,555–578,1642–1648` — compact prepared banks and preserved numerical results |

**Closure total — 10 resolved, 3 partially unresolved.**

## 4. KF49 custody and CSV regression

### P0-03 — Resolved under the amended manifest

The amended confirmation manifest at line 67 expressly permits container authentication and sequential skipping of historical records without numerical return parsing.

Independent synthetic checks established:

- All **2,557 gap dates** were rejected in both modes.
- All **5,114 date/mode combinations** passed.
- Gap records containing invalid numerical fields were skipped without numerical parsing.
- CRLF and LF streams were handled correctly.
- Standard equal-weighted block boundaries were respected.

The earlier literal physical-nonaccess objection is resolved by the prospective amendment.

### P2-01 — Residual validation defects

I reproduced the following behavior using synthetic compressed streams exclusively.

| Synthetic condition | Result |
|---|---|
| Premature full-window EOF | Correctly rejected |
| Duplicate in-window date | Correctly rejected |
| Reversed in-window date | Correctly rejected |
| Incorrect block titled `Number of Firms in Portfolios` | **Accepted** |
| Missing block title | **Accepted** |
| Historical record interleaved after 1,000 valid confirmation observations | **Accepted** |
| Final date containing exclusively missing-value sentinels | Accepted |

The interleaved historical record is a confirmed regression. Revision `ce3fbee3` rejected it at lines 338–340. Current HEAD skips it at lines 530–531 before checking chronology.

No forbidden numerical returns were parsed. The pinned upstream digest limits the practical exposure, so I retain P2 severity.

The final-date test also establishes that the endpoint check verifies the presence of the date key, without requiring a complete final observation.

## 5. Statistical and runtime regression verification

### Promotion and rehearsal

| Check | Result |
|---|---|
| IEEE-118 G2 rejects equality on both metrics | PASS |
| Development G3 retains inclusive equality | PASS |
| Confirmation C2 and C3 retain inclusive equality | PASS |
| Failed primary cannot be replaced by a challenger | PASS |
| Smoke rehearsal excluded | PASS |
| Synthetic KF49 rehearsal excluded | PASS |
| Alternate IEEE-118 rehearsal excluded | PASS |
| Incorrect rehearsal window or replay counts excluded | PASS |
| Registered rehearsal counts `8/16/16` | PASS |
| Weighted generator ranking and deterministic ties | PASS |
| Synthetic connectivity-preserving outage selection | PASS |
| Case57 dispatch and bounded infeasibility retries | PASS |

### Sharding and compact prepared banks

I independently reproduced the development work partition and compared the previous and optimized preparation implementations in memory.

| Verification | Result |
|---|---:|
| Registered work blocks | 897 |
| Shards with nine blocks | 63 |
| Shards with ten blocks | 33 |
| Distinct budget-specific replay keys | 38,040 |
| Distinct replay seed states | 38,040 |
| Scalar estimator executions | 399,480 |
| Three-domain smoke NPZ total | **98,726 bytes** |
| Conservative full-size synthetic NPZ total | **15,349,328 bytes** |
| Retained arrays byte-identical to previous implementation | **61/61** |
| Three-domain one-shard versus four-shard scientific results | **Byte-identical** |
| Frozen predictor comparison | **Byte-identical** |
| Repeated valid reduction | No recomputation |
| Changed shards or predictor | Rejected |

The scientific comparison excluded timing, partition-dependent metadata and their dependent digests.

One operational limitation remains. A process interruption between predictor publication and summary publication leaves an incomplete release pair that subsequent reductions reject at lines 1820–1822. This fails closed, although recovery requires intervention.

## 6. Python compatibility and test evidence

All 22 tracked Python files compiled successfully in memory under Python 3.10.12.

| Verification | Result |
|---|---:|
| Read-only pytest selection | **174 passed, 35 deselected** |
| Development protocol cases exercised through an in-memory harness | **26/26 passed** |
| Confirmation protocol cases exercised through an in-memory harness | **31/31 passed** |

The test selections overlap. The in-memory harness replaced filesystem publication, temporary storage, locking and subprocess execution where necessary.

I did not independently reproduce the fix report's unrestricted 209-test filesystem run. Actual cluster locking, shared-filesystem performance, live IEEE-300 feasibility and real confirmation-window coverage remain unverified.

## 7. Frozen manifests and protected implementation integrity

Both amended manifest digests match the current implementation pins.

| Manifest | SHA-256 |
|---|---|
| v2.2 development | `bb457d5aed1a765202d8c6413aa28ef4fc80c442cd812070169fbaff0d371da9` |
| Confirmation v1 | `3173c7f2b582980a9d47524a4a7f14f4537ad743cb3d0e9402c1ea1d7f603098` |

Both manifests remain unchanged from the pre-repair revision `a0adbf74`.

| Protected component | Verified Git identity | Result |
|---|---|---|
| `MetaPrior_FourPillars/` | `4c433236fa766b60d63370aa56afa02a8ca8219b` | **PASS** |
| `run_phase1_dev_study.py` | `a1519b825ce8bed468e1679b431cddf5d6546942` | **PASS** |
| `run_phase2_dev_study.py` | `5ac48298bd49d6c604ebf8483718973321e59c21` | **PASS** |

The protected identities match their historical revisions and current working-tree contents.

## 8. Final release decision

The development statistical corrections, benchmark provenance, rehearsal separation, OPF changes and cluster storage optimization are substantiated.

I identified **no additional independent P0 finding** beyond the two surviving original blockers.

The outstanding authorization defects prevent certification of a complete, single-shot sealed confirmation protocol. P2-01 also prevents a zero-regression determination.

No prospective development sweep or live confirmation was executed during this audit.

```text
P0_COUNT: 2
P1_COUNT: 0
VERDICT: NEEDS_FIX
```