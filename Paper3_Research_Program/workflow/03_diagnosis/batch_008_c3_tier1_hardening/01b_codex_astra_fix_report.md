Round 8 completed. **21 tests passed in 14.29 seconds with zero warnings** under `PYTHONPATH=. pytest -v -W error`. The requested dispatcher dry run exited **0**. All scheduler and transport checks ran locally through dry-run or mocked paths.

| Defect | Verification |
|---|---|
| `C3-P0-1` | Replay regenerated seed and sequential Thompson proposals using manifest `n_cand`. It rejected both the Periodic `0.5 * x_init` injection and swapped Thompson rows at `atol=1e-11`, `rtol=0`. |
| `C3-P0-2` | Both domains passed at `R_pop=200,000` with `failures=[]`. A failed population check blocked staging, and frozen aggregation rejected `--r-pop 199999` with exit `2`. |
| `C3-P0-3` | After 18 positive and 30 negative observations, the next 48-negative epoch reported `triggered=False`. Zero-budget `DriftA` scored delay **12** because no post-onset episode ran. |
| `C3-P0-4` | Collection rejected truncated, duplicate-key, non-finite, and manifest-mismatched summaries before local publication. The producer now emits the required verdicts and shard counts. |
| `C3-P1-1` | Receipts emit and strictly bind `R_test`, `n_epochs`, and `n_obs_live`. Tests rejected missing, mistyped, and mismatched values, plus tampering with either bootstrap setting. |
| `C3-P1-2` | The theory brief now states the fresh-crossing and episode resets, shift-invariant ARL and finite-horizon bounds, empirical switching hurdle, conditional Cert C sampling law, and causal scoring timeline. |
| `C3-P1-3` | Tests checked all **160** two-sided Hoeffding intervals at per-interval α **0.00000625**, giving familywise coverage ≥99.9%. All six required 2A references and all three required 2B references cleared `+0.05`. Gate 1 medians and Gates 2–3 bootstrap thresholds match the roadmap. |
| `C3-P1-4` | Mocked collection verified five-root isolation before recursive `chmod`, blocked publication on a changed post-collection stat, and surfaced the aggregate’s `INVALID_COHORT` diagnostic in the raised error. |

**Whitelist check:** exactly seven files changed under `candidate3_streaming_recert/`.

- [src/benchmarks/nonstationary_ops_benchmarks.py](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/src/benchmarks/nonstationary_ops_benchmarks.py:1062)
- [src/models/betting_edetector.py](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/src/models/betting_edetector.py:147)
- [src/optimizers/sr_swo_arms.py](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/src/optimizers/sr_swo_arms.py:793)
- [experiments/run_c3_qual_probe.py](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/experiments/run_c3_qual_probe.py:414)
- [experiments/dispatch_c3_cluster.py](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/experiments/dispatch_c3_cluster.py:379)
- [docs/01_literature_and_theory_brief.md](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/docs/01_literature_and_theory_brief.md:93)
- [tests/test_c3_wiring_and_contracts.py](/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/tests/test_c3_wiring_and_contracts.py:102)