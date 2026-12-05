All 13 tracked Candidate 3 files and `workflow/ROADMAP.md` matched commit `552506369c2da8312a7d8e8bf59ad728de64c3ff` byte for byte. The local branch and cached `origin` ref both resolve to that commit. No files were modified, no SSH hosts were contacted, and no cluster jobs ran.

## P0 — Blocking

None.

## P1 — Material hardening

- **`C3-P1-2` — The roadmap overstates the SR guarantee.** Line 45 gives a marginal-mean condition where the theory requires a conditional-mean null. A stationary, dependent, mean-zero input produced an average run length of `40.34` at `A=6000` and a 48-observation alarm probability of `0.6354` versus `48/A = 0.008`. Lines 36 and 46 also retain stale counts and misstate when simulation is billed. A triggered episode can spend budget even if it holds the incumbent. [ROADMAP.md](sandbox:/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/workflow/ROADMAP.md)
- **`C3-P1-3` — The roadmap omits a hard Gate 4 predicate.** In addition to positive utility LCBs, the code requires every static reference to be infeasible in at least one held-out epoch in every cell. The theory brief states this requirement, but roadmap line 58 does not. The KS threshold is also an empirical trigger rate over 20 fixed pairs, not a guaranteed power bound. [Aggregate gate code](sandbox:/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/experiments/run_c3_qual_probe.py)
- **`C3-P1-4` — A post-collection stat mismatch masks `INVALID_COHORT`.** The five-root check and pre/post stat ordering work, and ordinary aggregate failures surface the task log. When both failures occur, the `finally` block at line 390 replaces the aggregate exception, and the CLI prints only the isolation error. Reproduced with in-memory mocks. [Dispatcher](sandbox:/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/experiments/dispatch_c3_cluster.py)

## Verification Checklist (8/8)

| Item | Result |
|---|---|
| `C3-P0-1` | **Pass.** Replay used manifest `n_cand` to regenerate seed and sequential Thompson proposals. It rejected the Periodic `0.5 * x_init` injection and swapped Thompson rows at `atol=1e-11, rtol=0`. |
| `C3-P0-2` | **Pass.** The frozen population check precedes staging. `aggregate --r-pop 199999` returned `INVALID_COHORT`, exit `2`. At `R_pop=200,000`, both domains passed with no failures. The weakest required LCBs were `+0.075276` in 2A and `+0.073472` in 2B. |
| `C3-P0-3` | **Pass.** The 48-negative follow-up reported `triggered=False`. Zero-budget `DriftA` scored delay `12` because no actionable episode ran. |
| `C3-P0-4` | **Pass.** Both summary paths strictly parse and bind the required schema, run ID, completion, shard counts, digests, and verdict before publication. |
| `C3-P1-1` | **Pass.** Per-arm `R_test`, `n_epochs`, and `n_obs_live` are emitted and strictly bound. Both bootstrap settings reject tampering. |
| `C3-P1-2` | **Needs fix.** The theory brief matches the scoped mechanism, but the roadmap overstates the ARL guarantee and misstates spending. |
| `C3-P1-3` | **Needs fix.** All 160 checked constraint intervals use two-sided Bonferroni–Hoeffding bounds with at least 99.9% familywise coverage. Roadmap gate parity is incomplete. |
| `C3-P1-4` | **Needs fix.** Isolation checks work, but dual failures suppress the aggregate diagnostic. |

TIER1_VERDICT: NEEDS_FIX