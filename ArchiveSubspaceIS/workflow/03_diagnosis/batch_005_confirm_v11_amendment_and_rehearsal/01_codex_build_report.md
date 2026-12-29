Implemented all five Round 4 `confirm_v1.1` requirements in the three whitelisted files.

## Verification results

**267 passed, 0 failed, 0 skipped, 26 warnings** in 312.72 seconds using `pytest -q ArchiveSubspaceIS/tests/`.

All 26 warnings concern SciPy forwarding the existing `threads=1` option to HiGHS.

| Integrity check | Result |
|---|---|
| Frozen v2.2 source SHA-256 | Unchanged |
| Original `confirm_v1.0` manifest | Exact match |
| Amended `confirm_v1.1` manifest | Exact match |
| v2.2 manifest | Exact match |
| All three Round 4 review artifacts | Exact matches |
| Original v2.2 `all_passed=False` | Preserved |
| `MetaPrior_FourPillars/` | Zero diff |
| Whitelisted `git diff --check` | Passed |

Verified frozen `source_code_sha`:

`1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360`

## File changes

| File | Added | Removed |
|---|---:|---:|
| `src/archive_subspace_is/benchmarks/confirmation_domains.py` | 71 | 14 |
| `scripts/run_sealed_confirmation.py` | 399 | 77 |
| `tests/test_confirmation_protocol.py` | 617 | 10 |

**Working-tree disclosure:** `git diff --name-only` also lists two pre-existing modifications, `workflow/loop_active.json` and `workflow/loop_state_code.json`. Both retain their exact starting SHA-256 digests. Only the three authorized files acquired changes during this task.

## Edge cases verified

- **Provenance and custody** — altered manifests, missing or altered review artifacts, unpinned summaries, modified predictors, forged promotion passes, malformed evidence, reservation tampering, terminal failures and infrastructure retries.
- **Random streams** — exact live and rehearsal seeds, disjoint bootstrap streams, incorrect seed rejection and rehearsal eligibility checks.
- **Dual scorecards** — amended pass with original failure, both passing, binding failures, Holm step-down adjustments, missing and nonfinite statistics, RU violations, weight-identity drift, strict LCL thresholds, rotation failures, null failures and binding shift failures.
- **Decision testing** — structural OMC regret supplies the KF49 15% margin in both scorecards, following the Round 4 ruling.
- **Leakage diagnostics** — direct numerical comparison against saved hits and signed proposals, identical frozen replay draws and call counts, zero-hit banks, rank zero, abstention, zero hinge denominator, malformed pilot histories and finite JSON serialization.
- **Predictors** — both frozen rules, subgroup confusion counts, task-clustered bootstrap intervals, missing models, undefined labels, single-class samples and tied scores.

The guarded smoke run passed all seven pipeline checks. It produced 12 IEEE task-budget diagnostics and 45 predictor observations across 15 task clusters. Maximum weight-identity error was `2.22e-16`.

**Live confirmation remains sealed.** No live run or release-eligible rehearsal was performed. The smoke run correctly remained ineligible for live unlocking.