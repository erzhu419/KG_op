# Post-Build Tier-1 Read-Only Verification Audit — Candidate 3 (`SR-SWO`, `batch_007_c3_streaming_recert_build`)

Please perform a comprehensive, strictly `read-only` scientific code, statistical, and contract audit of Candidate 3 (`SR-SWO`) at pushed branch `paper3/streaming-recert-swo` commit `0843e4be82b9a4c9a8318553cc298ac0cef6767c` (matching local `/home/erzhu419/mine_code/KG_op/Paper3_Research_Program/candidate3_streaming_recert/` and `workflow/ROADMAP.md`).

Do NOT modify any file, do NOT contact remote SSH hosts, and do NOT launch multi-seed cluster sweeps.

## Verification Checklist
1. **Strict Causal `k -> k+1` Timeline (Zero Lookahead)**:
   - Verify `run_c3_arm`, `replay_c3_arm`, `score_campaign_on_ground_truth`, and `docs/01_literature_and_theory_brief.md` strictly deploy and score `x^{(k)}` during epoch `k` BEFORE observing `omega_k^{live}`, allow triggers/re-opt ONLY at end of `k in {1..K-1}` taking effect at `k+1`, bill `c_sw = 18.0` at `k >= 2` iff `x^{(k)} != x^{(k-1)}`, and align `first_breach_detection_delay_epochs` / `switched` flags consistently.
2. **Benchmarks, Population Regime Separation & Built-In RU Prefilter**:
   - Inspect `src/benchmarks/nonstationary_ops_benchmarks.py`: verify `eta_j = u_{eta_j} * min(L_max_j, tau_j / w_j)` ensures `w_j * eta_j <= tau_j` for all `[0,1]^d` across all 5 arms; verify strict physical bounds `F_bounds = (-65, 145)`, `f_infeas_floor = -66.0 < -65.0`, `tight_G_bounds(x)`, 4-namespace PCG64 stream isolation (`_LIVE_TELEMETRY_NS`, `_SIM_EVAL_NS`, `_GROUND_TRUTH_NS`, `_POP_VERIFY_NS`), and `verify_c3_population_regime_separation(R_pop=200_000)` 99.9% Hoeffding CI math.
3. **Detectors, Betting Cert C & GP Surrogate**:
   - Inspect `src/models/betting_edetector.py`: verify `MixtureSRBettingEDetector` supermartingale exactness (`R_{j,t}^{(g)} - t`), degenerate-bound handling (`L >= 0`, `U <= 0`), exact reset behavior, `TwoSampleCovariateDriftDetector`, `NaiveFixedSampleZDetector`, `HedgedBettingOneSidedTest`, `hurwitz_alpha_spending_delta`, `berger_iut_cert_c`, and `SAASMatern52GP` (analytical gradients, Dubrule LOO, zero-jitter PSD, variance floor `1e-10`, cap `25.0`, doc alignment).
4. **Equal-Engine 5-Arm Fairness & Zero Domain Leakage**:
   - Inspect `src/optimizers/sr_swo_arms.py`: verify identical `x_init_deployed`, `B_sim = 36,864`, `c_sw = 18.0`, equal `18 * R` cap across `Covariate-Drift`, `Naive-PValue`, and `SR-SWO`, causal `PERIODIC_CHECKPOINT_EPOCHS = (3, 7, 11, 15, 19, 23)` (`100%` of `B_sim`), shared `Certified-SAAS-SCBO` + switching gate, and zero hardcoded witness/domain knowledge inside candidate generation.
5. **Fail-Closed Aggregator, Gates 1–4, Bootstrap & 5-Root Cluster Dispatcher**:
   - Inspect `experiments/run_c3_qual_probe.py` & `experiments/dispatch_c3_cluster.py`: verify `replay_c3_arm` replays all decisions, detector stats, Cert C, switching, budget, and held-out scores from `X_sim_obs` alone; verify strict binding of shard + per-arm metadata (`alpha_cert`, `arl_threshold`, `B_sim`, `c_sw`, `R_eval`, `R_test`, `n_epochs`, `n_obs`), strict finite numeric & boolean validation (rejecting `"nan"`, lists, truncated receipts with CLI exit `2`), exact ROADMAP Gates 1–4 predicates, balanced paired seed-block bootstrap, per-seed median/outlier reporting, atomic `_write_json_exclusive` (`os.link` only), `git archive` staging from `paper3/streaming-recert-swo`, 5-root `realpath -m` + nanosecond `stat` isolation, and scheduled `collect_c3` with `cd {snap_dir};` + atomic POSIX `ln`.
6. **Theory-to-Code Alignment**:
   - Verify `docs/01_literature_and_theory_brief.md` and `workflow/ROADMAP.md` match the implementation without mathematical errors or overclaims, and check byte parity against pushed commit `0843e4be82b9a4c9a8318553cc298ac0cef6767c`.

## Output Format
Provide a concise, evidence-backed report with sections:
- `## P0 — Blocking` (with exact file/line references and reproducible counterexamples, or `None.`)
- `## P1 — Material hardening` (with exact file/line references, or `None.`)
- `## P2 — Checks that held`
- Final line: `TIER1_VERDICT: PASS` or `TIER1_VERDICT: NEEDS_FIX`.
