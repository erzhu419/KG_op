# Independent read-only final verification

**Verdict — NEEDS_FIX. Keep sealed confirmation locked.**

Audited HEAD `15da053a` against `79d3f862`, including the complete commit diff, frozen manifests, implementation and regression tests.

## 1. Closure assessment

| Finding | Status | Independent verification |
|---|---|---|
| P0-01 | **PARTIAL** | Scorecard recomputation and full-design validation pass. Shard provenance remains insufficiently verified. |
| P0-02 | **PARTIAL** | Terminal-state enforcement passes inside stages. Retry authorization remains incomplete. |
| P2-01 | **PASS** | Historical interleaving and incorrect or missing block titles are rejected. |
| New P1 | **OPEN** | An interruption immediately after reservation can permanently strand the authorized run. |

## 2. Remaining findings

### P0-01 — Contradictory shard provenance accepted

`confirmation_domains.py:180–218`

The implementation correctly recomputes G1–G5, rejects both IEEE G2 metrics at exactly `2.0`, validates the full design and reconstructs the batch identity.

However, shard verification checks filenames, count and hexadecimal formatting. The subsequent release comparison reuses the supplied shard map.

Independent synthetic reproductions yielded the following results.

| Evidence mutation | Verification result |
|---|---|
| IEEE G2 changed to `2.0` | Rejected |
| Missing shard digest | Rejected |
| Malformed shard digest | Rejected |
| Shard 0 assigned shard 1's digest | **Accepted** |
| All 96 shards assigned an identical digest | **Accepted** |

The producer serializes distinct shard indices at `run_phase2_v22_study.py:1817`. The duplicate-digest evidence also passed `_live_evidence()` with the unchanged rehearsal and predictor.

Complete provenance certification therefore remains unresolved.

### P0-02 — Infrastructure-only retry remains incomplete

`run_sealed_confirmation.py:59–68,945–957,969–985,1013–1015`

All 30 independently exercised in-stage exception classifications passed. Both `failed_terminal` and `completed` permanently blocked subsequent retries.

Two residual defects remain.

- Following a synthetic `KeyboardInterrupt`, both `G2 failed on node 42` and `no node crash occurred` authorized preparation to resume. Neither documents the scheduler or node crash required by the frozen manifest.
- A prepared-bank SHA-256 mismatch during an interrupted shard retry raised `ValueError` before entering `_stage`. The registry remained `interrupted_infra`. Restoring the original bytes allowed another retry to complete.

The terminal-state lock itself works correctly. The remaining defect concerns which failures and incidents qualify for retry.

### New P1 — Unrecoverable reservation interruption

`run_sealed_confirmation.py:888–900,927–934`

I reproduced an interruption immediately after reservation creation, leaving `state="preparing"` and `pending=[]`.

| Recovery attempt | `79d3f862` | HEAD |
|---|---|---|
| Ordinary restart | Rejected | Rejected |
| Documented infrastructure retry | Accepted | **Rejected** |

HEAD requires an incident to resume the existing reservation and subsequently rejects the retry because preparation has not started. This is a confirmed availability regression affecting the single authorized run.

### P2-01 — Closed

`confirmation_domains.py:549–576`

Both requested corrections are implemented correctly. All 11 repository parser cases and 22 additional synthetic full-window compressed-stream checks passed.

## 3. Integrity and verification

| Check | Result |
|---|---|
| `MetaPrior_FourPillars/` | **PASS** — `4c433236fa766b60d63370aa56afa02a8ca8219b` |
| `run_phase2_v22_study.py` unchanged since `79d3f862` | **PASS** — `218debfbac20315e0b9a333ad5a9dc3d1008c0cc` |
| Working-tree content and mode checks | **254/254 passed** |
| Frozen manifest digests | **PASS** |
| `git diff --check` | **PASS** |
| Protocol tests in read-only, in-memory harness | **71 passed** |
| Files edited | **Zero** |
| IEEE-300 or real KF49 assets opened | **Zero** |

The in-memory harness replaced filesystem publication, locking and subprocess execution. I did not independently reproduce the unrestricted 223-test run. Two pre-existing workflow-state modifications were present and remained untouched.

**Zero-regression certification cannot be issued.**

```text
P0_COUNT: 2
P1_COUNT: 1
VERDICT: NEEDS_FIX
```