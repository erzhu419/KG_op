# Neon Final Triage & Closure Record — Round 7 (`batch_007_phase0v2_stage_p_execution_and_verdict`)

- **Run ID**: `stage_p_pilot_v1` (remote `/home/zhengliang01/scheduleurm_work/L15_Stalactite_BO_paper3_cluster/stage_p_pilot_v1`, `shards/` and `collect/` sealed `chmod -R a-w`)
- **Authoritative Summary JSON (unchanged)**: `experiments/stage_p_pilot_summary.json` (`SHA-256 = 0324d375bafdf9e55bf0734351ddd6a45ee24bc50428e81842ccbcdc57009d0a`, machine verdict = `STAGE_P_KILL_OR_INCONCLUSIVE`, `80/80` shards complete, `all_theorem_b_inequalities_hold = true`)
- **Official Research Disposition (Dual-Model Signed Off)**: **`STAGE_P_KILL_DO_NOT_PROMOTE_PHASE1`**
- **Workflow State**: Paused at `--strategic-fork` for human decision.

## 1. Verified Gate Summary & Corrected Post-Mortem
All 5 precision corrections from ChatGPT `6 Pro` Max (`Paper3_R7_Empirical_Verdict_and_Strategic_Fork_30d8871.md`, `SHA-256 = b734c1f00144d297cfb1d0184098ed10a74f4b11c9e8c6ccc89b5fbc2948c38b`) are adopted verbatim into the permanent archive:
1. **`SAAS-MAP-SCBO` achieved the highest mean cost-integrated utility `A` in every cell** (`StochNet R1: 0.3843`, `StochNet R3: 0.3843`, `Ring R1: 0.5370`, `Ring R3: 0.5370`), while `PreqBank-Fixed100` slightly exceeded `PreqBank-NullFamily0` on both Ring cells (`0.5238`/`0.5220` vs `0.5143`) and tied `Adaptive` exactly on `StochNet R3` (`0.3413`).
2. **Primary aligned result & expansion policy falsified**:
   - `G1` FAIL: on `StochNet R1`, `Adaptive - SAAS = -0.1007 [-0.1659, -0.0359]` (~26.2% relative reduction) and `Adaptive - NullFamily0 = -0.0926 [-0.1467, -0.0397]`.
   - `G3` FAIL: `Adaptive - Fixed100 = -0.0386 [-0.0746, -0.0080]` on `StochNet R1` (corroborated by `-0.0214 [-0.0393, -0.0050]` on `Ring R1`) — the implemented `+500` expansion policy hurt utility over `Fixed100` in both aligned cells.
3. **`G2` (`0/4`) & `G4` (`Ring R3: 4/20 commits, mean 200 low calls > 150`) FAIL**: `G2` fails to establish non-inferiority (all four `R3` intervals span both `-0.03` and `0`); `G5` passes `6/6` within its registered terminal margins (e.g., `StochNet R1 SAAS - Adaptive = -1.298 [-2.503, -0.098]`, worse than SAAS but within the `5.0`-unit allowance).
4. **Exact mechanism & errata**:
   - Source experts were fitted pre-HF1, updated after HF9/HF10, and active in bank-based BO from HF11; HF15 governed the `+500` second purchase.
   - `Fixed600` on `StochNet R1` incurred `+11.30` units worse mean censored cost to first feasibility (`32.80` vs `21.50` for SAAS, including 1 censored failure at `B=52`, `19/20` vs `20/20` feasibility).
   - `Fixed600 - AmbientOnly600` CIs cross zero in both aligned cells; `L15` was not isolated as the sole cause, and `SAAS` still spent `21.5 / 52` units before first feasibility on StochNet (an early-feasibility window this transfer policy failed to exploit).
   - Exact `S15` medians: `1.091711` (`StochNet R1`), `0.001461` (`StochNet R3`), `1.879467` (`Ring R1`), `0.023837` (`Ring R3`); max Theorem B regret `0.223143551285 < log(1/0.80) = 0.223143551314`.
   - **Core scientific lesson**: Pathwise predictive log-loss regret protection (`Theorem B`) held 100%, but did **not** confer equal-cost optimization protection under policy divergence.

## 2. Strategic Fork Presented to Human Researcher
- **Option A (Recommended by both Neon & `6 Pro` Max)**: Cleanly archive `Latent_Stalactite_BO` v1/v2 (preserving all code, immutable 80-shard cluster archive, manifest, negative result, and reusable integrity/accounting harness; seeds `20–39` permanently retired as used evidence) and start a **fresh Paper 3 topic**.
- **Option B (Only if an independently motivated application exists)**: Do NOT tune priors/thresholds/encoders on the current benchmarks; require a fresh qualification study on a genuinely new application with local boundary-certifying constraint information (`g_L + eps <= 0` or `g_L - eps > 0`), real amortized/legacy economics, and decision-value-tied selective acquisition.
