**NEEDS_FIX — 2 P0 / 2 P1.** Do not clear Stage P for launch review.

The exact probes for all eight prior findings now pass. Four blockers remain in [run_stage_p_pilot.py](sandbox:/home/erzhu419/mine_code/KG_op/Latent_Stalactite_BO/experiments/run_stage_p_pilot.py).

- **P0 — HF15 pairing can still flip the purchase decision.** The forecast tolerance accepted Fixed100 at `S15=0.9999999999990052` and Adaptive at `1.0000000000010036` despite identical observations through HF15. With receipts consistent with Adaptive’s purchase, the synthetic 80/80 verdict flipped from kill to promote (lines 719–725, 865–868).
- **P0 — Committed runs can claim false feasibility.** Flipping only Adaptive’s recorded post-HF15 `g3` signs at algebraically infeasible points and refreshing the utility cache flipped a second 80/80 cohort from kill to promote. The verifier uses the submitted signs without checking them against the candidate points (lines 398–427, 472–475).
- **P1 — Contradictory provenance still passes.** Separate cohorts promoted with either mismatched paid-prefix digests between committed Adaptive and Fixed600 or an Adaptive receipt declaring `n_cand=1` against the frozen `600` (lines 368–392, 839–853).
- **P1 — Nonfinite summaries escape `INVALID_COHORT`.** Finite timing inputs of `1e308` overflowed the reported mean. The check raised under `-W error` and otherwise returned a promotion result the CLI could not serialize (lines 1083–1086, 1310).

All **10/10 archived files** are byte-identical to `78aa15ff`. No files were edited, no cluster jobs were launched, and no real benchmarks ran on seeds 20–39.