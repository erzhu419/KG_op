The pushed `paper3/ecpf-progressive-bo` branch resolves to `39e6cfffeacfe10677561fd2c2aa9b787b5a1d5a`. All 14 tracked Candidate 1 files and `workflow/ROADMAP.md` match that commit byte for byte. The workspace `HEAD` is on a different branch. [Verified GitHub commit](https://github.com/erzhu419/KG_op/commit/39e6cfffeacfe10677561fd2c2aa9b787b5a1d5a)

Sixteen targeted pytest cases passed under `-W error`, along with seven in-memory gate and bootstrap cases, a five-arm receipt replay, and all 16 held-out reference evaluations. The full suite was not run because some fixtures write files. No files were written, no SSH hosts were contacted, and no cluster jobs were launched.

## P0 — Blocking

None in the executable qualification path.

## P1 — Material hardening

- **The promotion brief omits the Cert B veto.** In a deterministic replay, Cert C held, the win test had crossed, and the current paired mean was `+0.09375`. The optimizer correctly pruned because Cert B had also crossed. The brief lists the promotion conditions without stating that Cert B takes precedence. `ecpf_arms.py:1073–1085`, `01_literature_and_theory_brief.md:66–67,163`.
- **The acquisition parity claim is too broad.** The three certified arms share the margin formula and all five share the batch schedule. But only the two uncertified arms use zero margins, and trust-region update rules differ. The executive brief and roadmap still claim strict zero-backoff parity or unconfounded superiority. `ecpf_arms.py:272–284,318–322`, `01_literature_and_theory_brief.md:16,159–163`, `workflow/ROADMAP.md:37–41`.
- **The GP variance description contradicts itself.** The safeguards are correctly documented, but the comparison table still claims an exact sample-variance diagonal, omitting both the floor and the cap. `01_literature_and_theory_brief.md:38,164`, `workflow/ROADMAP.md:36`.
- **The reported payoff is mislabeled.** Both domains correctly use the `−66.0` floor and average contract-capped payoffs without a second clip. The roadmap still calls the metric “Unclipped,” and the summary calls it `final_f_true_raw_mean`. `workflow/ROADMAP.md:13,44–45`, `run_c1_qual_probe.py:746,772`.

## Verification Checklist (11/11)

- **`C1-P0-1` — Pass.** The common clip contracts differences toward zero, and ServiceNet takes the minimum of two valid quotient bounds. Inventory A scenario 9679 returned `−65` for both designs, so `0` lay inside `[−0.450800000001, 1e−12]`. `stochastic_ops_benchmarks.py:55–64,378–399,585–627`, `test_c1_wiring_and_contracts.py:772–819`.
- **`C1-P0-2` — Runtime pass; brief needs correction.** With an incumbent, neither promotion route can use historical means, zero pairs, or a nonpositive current paired mean, even after an earlier win crossing. `ecpf_arms.py:1051–1085`, `test_c1_wiring_and_contracts.py:551–590,981–1013`.
- **`C1-P0-3` — Decision replay passes.** Manifest alphas govern all five arms, and replay checks exact budget, moments, pairings, stopping, audits, promotions, and event timing from `X_obs`. Redundant per-arm alpha labels are ignored and can disagree without changing replay or scores. `run_c1_qual_probe.py:419–449,527–555`, `ecpf_arms.py:1268–1319,1366–1367`.
- **`C1-P0-4` — Pass.** Gates 1–2 require AUC LCB `> 0`. Gate 3 uses trajectory safety and requires the uncertified control to exceed alpha. Gate 4 requires both references to lose in every cell and both pooled domains. `workflow/ROADMAP.md:46–50`, `run_c1_qual_probe.py:867–940`.
- **`C1-P1-1` — Code passes; parity wording remains open.** The three certified arms use `δ₁(alpha_feas)` and all five use `_shared_batch_size`. `ecpf_arms.py:272–284,339–380,677–697,818–830,1213–1231`.
- **`C1-P1-2` — Documentation remains open.** The `1e−10` floor, `25.0` standardized cap, and deterministic 256-point window are implemented and stated, but the exact-diagonal claim remains. `ecpf_arms.py:101–111,248–269`, `betting_cs_and_hetgp.py:458–471`, `01_literature_and_theory_brief.md:38,164`.
- **`C1-P1-3` — Floor passes; payoff labels remain open.** Both domains use `−66.0 < −65.0`, and the brief correctly defines the held-out capped-payoff mean. `stochastic_ops_benchmarks.py:236–249,311–316,513–518`, `01_literature_and_theory_brief.md:56–58`, `workflow/ROADMAP.md:44–45`.
- **`C1-P1-4` — Pass.** Six malformed checkpoint variants, including `"nan"`, lists, and integers used as booleans, returned `INVALID_COHORT` and CLI exit `2` without publication. `run_c1_qual_probe.py:365–388,472,550–563,708–716,1088–1095`.
- **`C1-P1-5` — Pass by source inspection.** Collection submits single-threaded `vram=0` work to the six-node pool and publishes from a unique retryable pending file. Sobol work drops from 80M to 10.24M design–scenario evaluations, with all 16 full-fidelity references retained. `dispatch_c1_cluster.py:395–435`, `run_c1_qual_probe.py:732–736`, `stochastic_ops_benchmarks.py:715–730`.
- **`C1-P1-6` — Pass by source inspection.** Local publication uses `fsync` and `os.link` with no direct-write fallback. Remote publication uses exclusive `ln`, and staging checks canonical disjointness and nanosecond metadata for all four frozen roots. `run_c1_qual_probe.py:187–198`, `dispatch_c1_cluster.py:62–67,96–117,212–220,301–303,399–413`.
- **`C1-P1-7` — Pass.** Pooled contrasts average the two regime effects within each matched seed before resampling seed blocks, preserving the regime balance on every draw. `run_c1_qual_probe.py:718–726,741,832–865`, `test_c1_wiring_and_contracts.py:735–756`.

TIER1_VERDICT: NEEDS_FIX