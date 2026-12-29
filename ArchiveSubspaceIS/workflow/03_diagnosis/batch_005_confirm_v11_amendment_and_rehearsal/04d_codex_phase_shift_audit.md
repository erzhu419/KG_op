## Independent audit — `confirm_v1.1a`

**No P0 or P1 defects identified in the five-file diff.** Read-only throughout. No sealed assets accessed.

### 1. DC phase-shift physics — PASS

- `confirmation_domains.py:646–687` — Correct MATPOWER incidence orientation, tap normalization, radians conversion, `base_mva` scaling and `f_shift` sign.
- `:730–771` — Correct `_load`, day-ahead LP inequalities, `flow0` and shift-independent flow slopes.
- `:726–727` — Maintenance reconstructs circulating flows using the original MVA base.
- `run_sealed_confirmation.py:390–420` — Preparation preserves the base and restoration recomputes the offset correctly.

Independent in-memory synthetic checks passed, including **18,432 direct-angle comparisons** with maximum error `1.99e-13 MW`, maintenance, dispatch constraints and a 125 MVA archive roundtrip.

Inherited `_evaluate` and `omc_halfspaces()` implementations remain outside the diff. Their new regression tests appear appropriate but were not executed. SciPy was unavailable, so numerical checks used NumPy and independent LP enumeration.

### 2. Protocol integrity

| Check | Result |
|---|---|
| `confirm_v1.0` pin `3173c7f2…` | Consistent |
| `confirm_v1.1` pin `21838f9e…` | Consistent |
| `confirm_v1.1a` pin `3e2ea4f4…` | SHA-256 recomputed, exact match |
| Failed receipt `4acdf000…` | SHA-256 recomputed, exact match |
| Receipt semantics | `failed_terminal`, `prepare`, `finished == {}` |
| `.sealed_confirmation_v1_1a_reservation.json` | Consistent |
| Live and rehearsal seeds | Preserved and disjoint |
| v2.2 `source_code_sha` | Expected `1b7fd67c…` retained |

**Scope limitation:** The diff-only restriction prevents independently rehashing the older manifests and frozen source, checking the `MetaPrior_FourPillars/` tree, or executing real `verify_confirmation_unlock` against `results/phase2_dev_v22/`. The added test explicitly exercises that verifier with `require_live_release=False`, but can skip when artifacts are absent.

### 3. Findings

**P2 — Stale protocol label.** `protocol_manifest_confirm_v1_1a.json:190` still names `confirm_v1.1` in `failure_reporting_policy`, while the binding scorecard now identifies `confirm_v1.1a`. Documentation inconsistency only. The preserved `confirm_v1_1_scorecard` serialization key is intentional.

**Clear for development rehearsal within the audited scope.** Live authorization remains subject to the actual release and rehearsal verification.

```text
P0_COUNT: 0
P1_COUNT: 0
P2_COUNT: 1
VERDICT: CLEAR_FOR_REHEARSAL
```