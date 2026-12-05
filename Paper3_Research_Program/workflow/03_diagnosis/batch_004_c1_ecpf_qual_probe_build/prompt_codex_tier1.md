# Tier-1 Read-Only Scientific Code & Contract Verification (`Candidate 1: ECPF-SCBO`)

Please perform a thorough, independent **READ-ONLY** verification of the newly built **Candidate 1 (`ECPF-SCBO`: Anytime-Valid CRN-Envelope Progressive-Fidelity Stochastic Constrained BO)** qualification codebase under `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate1_progressive_fidelity/` before we launch the 60-shard cluster pilot on `node001–node006`.

## Scoped Files (Inspect ONLY under `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/`)
- `workflow/ROADMAP.md`
- `candidate1_progressive_fidelity/docs/01_literature_and_theory_brief.md`
- `candidate1_progressive_fidelity/src/benchmarks/stochastic_ops_benchmarks.py`
- `candidate1_progressive_fidelity/src/models/betting_cs_and_hetgp.py`
- `candidate1_progressive_fidelity/src/optimizers/ecpf_arms.py`
- `candidate1_progressive_fidelity/experiments/run_c1_qual_probe.py`
- `candidate1_progressive_fidelity/experiments/dispatch_c1_cluster.py`
- `candidate1_progressive_fidelity/tests/test_c1_wiring_and_contracts.py`

**Strict Scope**: Stick strictly to concrete code, mathematical, statistical, fairness, receipt-replay, and cluster-staging facts against `workflow/ROADMAP.md` and `docs/01_literature_and_theory_brief.md`. Do NOT propose off-roadmap feature creep.

## Forensic Verification Checklist
1. **5-Arm Fairness, Equal Budget & Filtration Integrity (`ecpf_arms.py`, `betting_cs_and_hetgp.py`)**:
   - Verify all 5 arms (`Full-R-SAAS-SCBO`, `Certified-Full-R-SAAS-SCBO`, `Certified-Fixed-Low-r-Verify`, `Uncertified-Progressive-SCBO`, `ECPF-SCBO`) strictly respect `total_replications_used <= C_tot = 40,960` (`c_upfront = 0`), bit-identical cheap-feasible `X_init` (`n_init = 12`) and matched `"init"` streams, identical `HetSAASMatern52GP`, identical SCBO TR controller (`n_cand = 384`), and identical analytical certification margin `_analytical_cert_margins` + identical Berger IUT Betting-CS Cert C across all 3 certified arms!
   - Verify **Mechanism A zero-leakage fresh per-candidate CRN filtration**: every adaptive candidate $t$ draws a fresh independent scenario stream disjoint from `R_test = 10,000`, every incumbent pairing replication (`r <= 128`) is explicitly billed inside `C_tot`, and `ECPF-SCBO`'s pairing decision depends strictly on $\mathcal{H}_{t-1}$ and Cert A survival (zero data-peeking).
2. **Martingale Betting CS & Heteroscedastic GP Mathematical Soundness (`betting_cs_and_hetgp.py`, `stochastic_ops_benchmarks.py`)**:
   - Verify `hurwitz_alpha_spending_delta` satisfies $\sum_{t=1}^\infty \delta_t(\alpha) \le \alpha$ analytically.
   - Verify `HedgedBettingOneSidedTest` enforces strict predictable betting (`lambda_i` depends ONLY on `0..i-1`), strictly positive wealth factors, degenerate-envelope handling (`lo >= mu_0`, `hi <= mu_0`), and valid non-asymptotic Type-I control via running maximum.
   - Verify `tight_G_bounds(x)` and `crn_diff_bounds(x_t, x_inc)` are strictly $\mathcal{H}_{t-1}$-measurable and NEVER violated across scenarios, AND `f_infeas_floor = F_bounds[0]` is strictly below all feasible objectives.
   - Verify `HetSAASMatern52GP` analytical gradients, Dubrule LOO with heteroscedastic diagonal `obs_vars`, and zero-jitter `sample_exact_psd`.
3. **Anti-Artifact Benchmark Sanity & Ground-Truth Isolation (`stochastic_ops_benchmarks.py`)**:
   - Verify `midpoint_0p5`, `corner_0p2`, `corner_0p8`, and `nominal_policy` are all strictly infeasible on `R_test = 10,000`, and `R_test = 10,000` is strictly disjoint from optimization scenario streams.
4. **Fail-Closed Aggregator & Cluster Dispatcher Integrity (`run_c1_qual_probe.py`, `dispatch_c1_cluster.py`)**:
   - Verify frozen 60-shard contract enforcement (`seeds 0..14` unique, `C_tot=40960`, `R=1024`, `R_test=10000`, `allow_custom_cohort=True -> TEST_COHORT_NON_QUALIFYING`), strict finite numeric array checks, stream-by-stream replay & held-out `R_test` replay, CLI exit `2` on `INVALID_COHORT`, `git archive` staging from `paper3/ecpf-progressive-bo`, all-`.py` digest parity, 4-root `stat` isolation, `cd ...;` + retryable `collect_c1`, and atomic exclusive JSON publication.
5. **Run read-only deterministic verification** (NEVER run live cluster submits or multi-seed sweeps).

## Required Output
- Findings grouped strictly by `P0` (blocking), `P1` (material hardening), `P2` (minor/checks that held) with exact file + line references.
- Final line: `TIER1_VERDICT: PASS` (if `P0 == 0` and `P1 == 0`) or `TIER1_VERDICT: NEEDS_FIX`.
