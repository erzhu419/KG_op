# Round 3 Triage & Closure Decision — Candidate 2 (`Safe-CB-FNSCBO`) Archived (`KILL_C2_ADVANCE_C1`)

- **Audited Code Commit**: `01772f31f603fffae5135ac28bc81693121b6078` (`paper3/causal-blanket-fnbo`, Tier-1 Codex `PASS`, `0 P0 / 0 P1`, `87/87` warning-strict tests)
- **Empirical Summary Commit**: `1f7c9dc6a3522550e123e115e75528db14db1dbd` (`c2_qual_probe_summary.json`, `sha256 = b4e48ff7573ce4962ecdf390eb1af0214adae627a3c767eb27c6e126c42a8c02`, `60/60` shards on `node001–node006`)
- **Authoritative Machine Verdict**: `C2_QUAL_FAIL_ADVANCE_CANDIDATE_1`
- **ChatGPT Web `6 Pro` Max Verdict (`03_web_diagnosis.md`, 612.9s thinking, `model_downgrade_suspected=false`)**: **`STRATEGIC_VERDICT: KILL_C2_ADVANCE_C1`**

## Independent Neon Verification of `6 Pro` Findings
Neon independently evaluated the box midpoint $x_0 = 0.5\mathbf{1}$ locally against `build_c2_benchmark(...)` across all 6 cells (`verify_midpoint.py`) and confirmed `6 Pro`'s numbers to 6 decimal places:
- `SupplyNet60D/R1`: `feas=True, f=1.204512, u=0.933943` (beats max arm mean `A = 0.5626`)
- `SupplyNet60D/R2`: `feas=True, f=1.287373, u=1.000000` (beats max arm mean `A = 0.6162`)
- `TrafficGrid64D/R1`: `feas=True, f=1.169704, u=0.816712` (beats max arm mean `A = 0.5838`)
- `TrafficGrid64D/R2`: `feas=True, f=1.255815, u=0.970506` (beats max arm mean `A = 0.6700`)

Combined with:
1. Zero incremental value of the misspecification shield over `Naive-FN-SCBO` (`Safe - Naive < 0` on all 4 R1/R2 cells; `Traffic/R3` failed non-inferiority `-0.0239 [-0.057, +0.009]`);
2. Fundamental theoretical flaws identified by `6 Pro` (infinite KL against deterministic Dirac target, invalid Pinsker-only TS regret bridge, mismatched deterministic-vs-noisy separation in Theorem 1, and Mukherjee et al. 2024 `arXiv:2411.03028` prior art);
3. Rescuing C2 would require simultaneously replacing benchmarks, metrics, scoring target, expert bank, and theorems — a full speculative redesign rather than a targeted bug fix.

## Decision
**ACCEPT `KILL_C2_ADVANCE_C1`**. Cleanly freeze/archive `candidate2_causal_blanket/` on branch `paper3/causal-blanket-fnbo` (preserving the negative qualification record, verified structured-surrogate contrasts, and conditional-vs-rollout counterexample), and immediately advance to **Candidate 1 (`Envelope-Certified Progressive-Fidelity Stochastic Constrained BO`)** per the user's pre-authorized `2 -> 1 -> 3` sequential funnel.

## Mandatory Guardrails Carried Forward Into Candidate 1
1. **Method-Independent Operational Benchmark + Midpoint/Nominal Sanity Gate**: Every Candidate 1 simulator MUST be a genuine stochastic multi-scenario operational model where midpoint $x_0 = 0.5\mathbf{1}$, uniform/nominal policies, and naive low-replication guesses are explicitly tested BEFORE any optimizer runs (must NOT saturate utility or beat BO; report raw objectives & constraints alongside any normalized metric!).
2. **Brutal Fairness Control**: Include **`Fixed-Low-r + Top-k Verification`** (using the exact same total scenario-replication budget $C_{\mathrm{tot}}$!) alongside `Full-R SAAS-SCBO` and `Uncertified-Progressive-SCBO` to isolate genuine **anytime-valid adaptive stopping + CRN paired-difference envelope** value!
3. **Airtight, Assumption-Matched Theory**: Prove ONLY genuinely true, assumption-matched theorems (non-asymptotic anytime-valid betting / Empirical-Bernstein martingale false-elimination & false-feasibility control under genuine stochastic noise — zero deterministic-KL traps, zero unproved Pinsker-TS leaps!) AND sharp non-overlap with Paper 1 (`SC-OLH-KG`).
