## Fix cycle 1 complete

**All 14 items implemented. All 377 tests passed.** The protected Study 1 source diff is **0 bytes**.

### Rehearsal calibration

Registered seed `20309901`, eight calibration days per regime.

| Regime | Draws/day | Event rate | Resolved days | Resolved winners | Valid |
|---|---:|---:|---:|---|---|
| case57 2A-Rare | 2,048 | 1.501465% | 3/8 | 1, 3 | PASS |
| case57 2A-Common | 2,048 | 25.000000% | 7/8 | 1, 2, 3 | PASS |
| Supply-120-NL | 4,096 | 2.502441% | 2/8 | 2, 3 | PASS |

All three regimes satisfy `len(resolved_winners) >= 2`. Both OPF calibrations recorded zero unresolved solver classifications.

### All 14 findings

| Item | Status | Verification |
|---|---|---|
| P0-01 | PASS | Qualification requires distinct statistically resolved winners. |
| P0-02 | PASS | Binding CI `[-1, +2]` fails S2-4. Fixed-bank `[-1, -1]` remains diagnostic. |
| P1-01 | PASS | Intact paired task bootstrap. Empirical variance was 0.926× analytical variance. |
| P1-02 | PASS | Complete integrity family with 1,215 probability tests and 243 bracket checks. Missing coverage fails closed. |
| P1-03 | PASS | Shared-bank draws propagate into angle labels and concordance bounds. |
| P1-04 | PASS | Manifest scope corrected. Six-policy scenario coverage verified. |
| P1-05 | PASS | Regional reserve, interruption penalty and carrying-cost redistribution implemented. |
| P1-06 | PASS | Angle constraints enforced. The 70 MW counterexample produces positive corrective losses under all six policies. |
| P1-07 | PASS | Mandatory acquisition receipt with source, release, size and SHA-256 verification before reservation and parsing. |
| P1-08 | PASS | Fresh-process import isolation verified. Local radial certificate matches all 18 registered calculation cells. |
| P1-09 | PASS | Atomic completion records survive injected failures with precise failure coordinates. |
| HPC-01 | PASS | HiGHS pinned to one thread. Native thread count remained one. |
| HPC-02 | PASS | Deterministic N-2 selection cached per loaded grid. |
| HPC-03 | PASS | Replay-block sharding defaults to 16. One-shard and four-shard reduced JSON files are byte-identical. |

### Verification results

| Check | Result |
|---|---:|
| Study 2 test suite | **47 passed** |
| Protected Study 1 test suite | **330 passed**, 41 warnings |
| Protected source diff against `14ac04dc…` | **0 bytes** |
| MetaPrior working-tree diff | **0 bytes** |
| Frozen historical source hashes | Unchanged |
| Manifest seeds, budgets and binding gates | Unchanged |

Across every planned shard count from 48 through 128, the maximum nominal OPF workload spread was **0.594%** of the mean.

### Updated digests

- Study 2 executable SHA-256  
  `eb89ea087cfe3ff8e80950cc8921a16c0cc2ff13529c4edeec1e47249f802572`
- Manifest SHA-256  
  `2d701d8750d3f7f57d533bd5c0533df79ceb3c3354cfb244603d117ea600bd82`

### Remaining deployment considerations

The revised policy menu uses a seeded daily critical-load composition and was evaluated against rehearsal calibration outcomes. Live separation and actual cluster runtime remain unverified. Acquisition authenticity depends on an independently supplied receipt.

Only eight whitelisted files were modified. `loao_v3.py` required no changes. The previously untracked Study 2 executable and test files remain uncommitted.

**No live asset was downloaded, no live reservation was created, and no large sweep was run.**