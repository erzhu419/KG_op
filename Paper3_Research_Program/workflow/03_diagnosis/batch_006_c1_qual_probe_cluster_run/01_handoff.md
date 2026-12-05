# Round 6 Strategic Qualification Review — Candidate 1 (`ECPF-SCBO`) Live 60-Shard Cluster Probe (`c1_qual_v1`)

## 1. Repository, Commit & Verified Provenance
- **Public Repository**: `https://github.com/erzhu419/KG_op`
- **Dedicated Branch**: `paper3/ecpf-progressive-bo`
- **Audited Frozen Run Commit**: `41e73a86123175f40b37b13702806df77d541ec1` (Tier-1 Codex `read-only` audit: **`TIER1_VERDICT: PASS`**, `0 P0 / 0 P1`, `53/53 pytest -W error` green)
- **Summary Published Commit**: `c0976fffcf5a24461d98ef17868008afd33b312e` (adds verified `experiments/c1_qual_probe_summary.json` + 1-line `cd {snap_dir};` fix in local downloader `dispatch_c1_cluster.py`)
- **Cluster Execution**: `60/60` shards (`4` cells × `15` paired seeds `0..14` × `5` arms = `300` runs at strict equal budget `C_tot = 40,960`, `R = 1,024`, held-out `R_test = 10,000`, `f_infeas_floor = -66.0 < L_F = -65.0`) executed on `node001–node006` (`t229926–t229931`, `6 done / 0 failed`), aggregated via full deterministic state-machine receipt replay + `100,000` balanced paired seed-block bootstrap (`sha256 = c5681d43e82803cb...`).
- **Context in Sequential Funnel (`2 -> 1 -> 3`)**: Candidate 2 (`Safe-CB-FNSCBO`) was cleanly killed & archived (`KILL_C2_ADVANCE_C1`). Candidate 1 (`ECPF-SCBO`) is currently under evaluation; Candidate 3 (`Streaming Recertification & Switching-Aware Selective Re-Optimization`) is waiting in reserve if Candidate 1 hits a structural ceiling.

---

## 2. Qualification Scoreboard (`c1_qual_v1`: 3.5 / 4 Gates Passed, Verdict = `C1_QUAL_FAIL_ADVANCE_CANDIDATE_3`)

| Qualification Gate (Frozen `ROADMAP.md`) | Status | Exact 60-Shard Evidence (`seed_block_paired_balanced_regimes`, 95% Bootstrap CI) |
|---|---|---|
| **Gate 4 — Midpoint & Nominal Sanity** (ALL 4 cells + BOTH domains) | **PASS (12/12)** | All 16 references strictly infeasible on `R_test=10,000`. `ECPF-SCBO` beats `midpoint_0p5` & `nominal_policy` by **`+62.99`** `[+53.35, +72.11]` (Inventory30D, `15/15` seeds) & **`+74.18`** `[+64.50, +82.66]` (ServiceNet28D, `15/15` seeds); all 4 cells individually `LCB > +45`. **Zero trivial-policy artifact.** |
| **Gate 3 — Trajectory Safety vs `Uncertified-Progressive-SCBO`** | **PASS (5/5)** | **`ECPF-SCBO`: `0.0%` (`0/60`) trajectory AND terminal false-certification!** `Uncertified-Progressive-SCBO`: **`76.7%` trajectory / `33.3%` terminal** false-cert on Inventory30D (`73.3%/80.0%` traj), **`73.3%` trajectory / `50.0%` terminal** on ServiceNet28D (`60.0%/86.7%` traj). |
| **Gate 2 — Beat `Certified-Fixed-Low-r-Verify`** (`240×128 + 10×1024`, same Berger IUT Cert C) | **PASS (4/4)** | **Inventory30D**: AUC **`+30.75`** `[+21.74, +39.87]` (`15/15` wins!), Terminal **`+25.69`** `[+8.68, +42.02]`, Feasible `80.0%` vs `43.3%`. **ServiceNet28D**: AUC **`+41.49`** `[+31.48, +51.16]` (`15/15` wins!), Terminal **`+4.41`** `[-11.27, +21.56]`, Feasible `86.7%` vs `76.7%`. |
| **Gate 1a — Beat `Certified-Full-R-SAAS-SCBO`** (`40×1024`, exact same Berger IUT Cert C) | **PASS (2/2)** | **Inventory30D**: AUC **`+7.56`** `[+0.21, +15.37]` (`10/15`), Terminal **`+1.08`** `[-7.52, +10.36]`, Feasible `80.0%` vs `80.0%`. **ServiceNet28D**: AUC **`+17.36`** `[+8.90, +27.11]` (`14/15` wins!), Terminal **`+0.73`** `[-13.09, +17.31]`, Feasible `86.7%` vs `86.7%`. |
| **Gate 1b — Beat UNCERTIFIED `Full-R-SAAS-SCBO`** (`40×1024`, empirical $\hat{g}\le 0$) | **FAIL (0/2)** | **Inventory30D**: AUC **`-8.04`** `[-16.38, +0.43]`, Terminal **`-0.21`** `[-12.96, +12.44]` (while `Full-R` has **`53.3%` trajectory / `26.7%` terminal false-cert**!). **ServiceNet28D**: Terminal **`+20.58`** `[+8.99, +32.07]` (huge win!), AUC **`+6.46`** `[-2.19, +14.92]` (just missed `LCB > 0`; on `RegimeB` alone, ECPF beat `Full-R` on BOTH AUC **`+12.16`** `[+0.06, +24.94]` and Terminal **`+32.00`** `[+9.38, +56.45]`!, while `Full-R` has **`53.3%` trajectory / `30.0%` terminal false-cert**!). |

---

## 3. Forensic Telemetry X-Ray (Extracted Directly from Frozen Remote Shards)

| Cell | Arm | `n_cand` | `n_prom` | `mean_rx` | `mean_rinc` | `first_cert` (`n/15 @ C`) | Final True Feas Obj | Anytime AUC | Traj False-Cert | Stop Reasons (`ECPF` / `Uncert`) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| **Inv30D / RegA** | `ECPF-SCBO` | 45.7 | 3.27 | 852.5 | 43.1 | 12/15 @ 20,075 | `-3.92` | `-34.84` | **0.0%** | `cert_A=143, cert_B=2, cert_C_prom=49, full_R=477` |
| | `Certified-Full-R` | 40.0 | 3.47 | 1024.0 | 0.0 | 10/15 @ 20,275 | `-14.19` | `-40.85` | **0.0%** | `full_R=600` |
| | `Full-R` (uncert) | 40.0 | 8.20 | 1024.0 | 0.0 | 15/15 @ 11,332 | `+1.82` | `-21.37` | 40.0% | `full_R=600` (20.0% terminal false-cert) |
| | `Cert-Fixed-Low-r` | 240.0 | — | 128.0 | 0.0 | 4/15 @ 35,840 | `-44.56` | `-63.37` | **0.0%** | `fixed_r0=3600` + top-10 audit |
| | `Uncert-Prog` | 60.4 | 9.47 | 376.6 | 301.6 | 15/15 @ 2,172 | `-6.12` | `-22.15` | 73.3% | `naive_inf=293, naive_sub=286, prom=142, full_R=175` |
| **Inv30D / RegB** | `ECPF-SCBO` | 47.0 | 4.20 | 817.2 | 54.2 | 12/15 @ 13,984 | `-2.10` | `-25.17` | **0.0%** | `cert_A=143, cert_B=10, cert_C_prom=63, full_R=474` |
| | `Certified-Full-R` | 40.0 | 3.33 | 1024.0 | 0.0 | 14/15 @ 22,747 | `+6.02` | `-34.28` | **0.0%** | `full_R=600` |
| | `Full-R` (uncert) | 40.0 | 9.87 | 1024.0 | 0.0 | 15/15 @ 12,561 | `-7.40` | `-22.57` | 66.7% | `full_R=600` (33.3% terminal false-cert) |
| | `Cert-Fixed-Low-r` | 240.0 | — | 128.0 | 0.0 | 9/15 @ 34,930 | `-12.82` | `-58.15` | **0.0%** | `fixed_r0=3600` + top-10 audit |
| | `Uncert-Prog` | 65.9 | 11.60 | 350.0 | 271.9 | 15/15 @ 3,172 | `-14.39` | `-17.56` | 80.0% | `naive_inf=323, naive_sub=295, prom=174, full_R=187` |
| **Svc28D / RegA** | `ECPF-SCBO` | 48.3 | 6.20 | 789.2 | 59.4 | 12/15 @ 10,011 | `+2.56` | `-15.60` | **0.0%** | `cert_A=179, cert_B=0, cert_C_prom=93, full_R=438` |
| | `Certified-Full-R` | 40.0 | 4.33 | 1024.0 | 0.0 | 13/15 @ 18,826 | `+7.68` | `-27.27` | **0.0%** | `full_R=600` |
| | `Full-R` (uncert) | 40.0 | 7.60 | 1024.0 | 0.0 | 14/15 @ 10,094 | `-6.60` | `-16.36` | 46.7% | `full_R=600` (26.7% terminal false-cert) |
| | `Cert-Fixed-Low-r` | 240.0 | — | 128.0 | 0.0 | 12/15 @ 33,195 | `+5.96` | `-52.32` | **0.0%** | `fixed_r0=3600` + top-10 audit |
| | `Uncert-Prog` | 78.3 | 13.53 | 289.3 | 233.6 | 15/15 @ 2,709 | `-17.65` | `-10.69` | 60.0% | `naive_inf=347, naive_sub=443, prom=203, full_R=170` |
| **Svc28D / RegB** | `ECPF-SCBO` | **88.8** | **6.53** | **424.1** | 37.1 | **14/15 @ 10,507** | **`+13.80`** | **`-7.62`** | **0.0%** | **`cert_A=810`**, `cert_B=0, cert_C_prom=98, full_R=410` |
| | `Certified-Full-R` | 40.0 | 4.07 | 1024.0 | 0.0 | 13/15 @ 21,189 | `+7.22` | `-30.66` | **0.0%** | `full_R=600` |
| | `Full-R` (uncert) | 40.0 | 7.73 | 1024.0 | 0.0 | 13/15 @ 12,130 | `-18.20` | `-19.78` | 60.0% | `full_R=600` (33.3% terminal false-cert) |
| | `Cert-Fixed-Low-r` | 240.0 | — | 128.0 | 0.0 | 11/15 @ 33,606 | `+1.59` | `-53.86` | **0.0%** | `fixed_r0=3600` + top-10 audit |
| | `Uncert-Prog` | 98.9 | 12.93 | 231.7 | 182.6 | 15/15 @ 2,374 | `-23.58` | `-16.53` | 86.7% | `naive_inf=629, naive_sub=509, prom=194, full_R=141` |

### Three Key Diagnostic Findings from the Telemetry
1. **Certificate B (CRN Suboptimality Pruning) Is Practically Inert (`12 / 3,446 = 0.35%` prunes — `0 / 2,056` on ServiceNet!) while Billing `43–59` Incumbent Reps/Candidate**:
   - Because `crn_diff_bounds(x_t, x_inc)` uses a conservative worst-case L1 Lipschitz sum that quickly saturates near `[-210, +210]` (width `420`) and pairing is capped at `r <= 128`, `HedgedBettingOneSidedTest` on `D_i` almost never crosses `1/(delta_t/3) ~ 3,700` within `128` pairs. By contrast, `Uncertified-Progressive-SCBO`'s `naive_z_suboptimal` pruned **`1,533` candidates** (`286 + 295 + 443 + 509`), demonstrating huge latent suboptimality pruning headroom if Cert B had real power!
2. **Whenever Pruning Fires at Scale (`ServiceNet/RegimeB`: `cert_A = 810`, `n_cand = 88.8`), `ECPF-SCBO` Dominates EVERY Arm — Including Uncertified `Full-R`!**:
   - On `ServiceNet/RegimeB`, `ECPF-SCBO` achieves `93.3%` true feasibility (`0.0%` false-cert), `+13.80` terminal vs `+7.22` (`Certified-Full-R`) / `+1.59` (`Certified-Fixed-Low-r`) / `-18.20` (`Full-R`) / `-23.58` (`Uncert-Prog`), AND strictly positive 95% AUC LCB against **`Full-R` (`+12.16` `[+0.06, +24.94]`), `Certified-Full-R` (`+23.04` `[+11.59, +35.20]`), AND `Certified-Fixed-Low-r` (`+46.24` `[+35.85, +55.62]`)**!
3. **Why Terminal Profit Over `Certified-Full-R` Was Flat (`+1.08` Inventory, `+0.73` ServiceNet) Despite Strong Anytime AUC (`+7.56`, `+17.36`)**:
   - On 3 of 4 cells, `ECPF-SCBO` screened only `45.7–48.3` candidates vs `Certified-Full-R`'s `40.0` (`+15–20%` throughput only!) because `~65–70%` of candidates hit `full_R = 1024` (neither pruned by Cert A/B nor certified early at `r = 256/512`). And when `Cert C` was already satisfied at `r = 256` or `512` (104 promotions happened at `r <= 512`), `ECPF-SCBO` still burned `+128` incumbent reps even though Cert B never fired!

---

## 4. Specific Questions for Your Strategic Verdict (`6 Pro` Max)

Please give us an unflinching, referee-grade strategic diagnosis targeting *Operations Research* / *Management Science* (or *NeurIPS*/*ICML*):

1. **Fundamental Paper-Worthiness & Structural Diagnosis**:
   - Unlike Candidate 2 (which collapsed on midpoint artifacts and zero mechanism value), Candidate 1 already shows **clean zero-artifact, 0.0% false-certification, massive 15/15-seed dominance over `Certified-Fixed-Low-r-Verify` (`+30.75/+41.49` AUC), and statistically significant anytime AUC gains over `Certified-Full-R` (`+7.56/+17.36`)** — yet fails Gate 1b (vs *uncertified* `Full-R`, which has `40–67%` trajectory false-cert) and shows **flat terminal profit (`+1.08/+0.73`)** over `Certified-Full-R` because **Cert B is dead (`0.35%`)** and **`mean_rx = 789–853` on 3 of 4 cells**!
   - Is this a **fixable mechanism bottleneck** (dead Cert B + overly conservative pruning alpha/envelope + `full_R` stall on unpromising near-boundary points), OR a **fundamental theoretical ceiling** of distribution-free bounded betting CS in continuous 30D SAA BO (i.e., even an optimal valid betting test on `[-210, +210]` or `[-0.55, 5.85]` cannot screen 3–5× more candidates than `Full-R` at `R = 1,024`)?
2. **Concrete Rescue Architecture (ONLY If Truly Principled & Non-Cheating)**:
   - Remember: **Certificate C (feasibility certification)** MUST remain 100% exact non-asymptotic anytime-valid (`<= alpha_feas = 0.05`, `0.0%` false-cert!).
   - What about **early pruning (Cert A & Cert B)**, which governs *exploration efficiency* rather than feasibility soundness?
     - Option (i): **Tighter exact CRN / empirical-Bernstein / variance-adaptive paired CS** or **removing the dead `crn_diff_bounds` worst-case Lipschitz bottleneck** (e.g., can we tighten `crn_diff_bounds` or use a principled **scale-free / Studentized / sequential-t / e-process for paired suboptimality** — e.g. Wang & Ramdas / Pérez-Ortiz anytime-valid scale-invariant $t$-e-process under symmetry, or **valid finite-sample empirical-Bernstein CS**, or **decoupled `alpha_prune` + GP-informed pruning / multi-stage allocation** without compromising Theorem 1 feasibility soundness)?
     - Option (ii): **Eliminating the `full_R` stall on non-certifiable boundary candidates**: Notice `410–477` candidates per cell ran all the way to `r = 1024` without being pruned OR certified! Why? Once `r = 256` or `512`, if a candidate has empirically violated constraints (`hat_g_j > 0`) or cannot plausibly pass Cert C by `r = 1024` (futility stopping — a standard clinical-trial **conditional power / futility rule**!), stopping for **futility** preserves **100% of Theorem 1 Cert C soundness** (futility can ONLY reduce false certifications, NEVER increase them!) while freeing 50–75% of wasted `full_R = 1024` replications to explore `120–200+` candidates!! Wait — let us know if **Exact Cert C + Anytime-Valid Cert A + Futility / Predictive-Certification Early Stopping (plus/minus CRN Cert B)** is **theoretically cleaner, stronger for *OR*/*MS*, and genuinely unassailable** (or if a referee would attack futility as sacrificing Theorem 1(3) safe-elimination)!
     - Option (iii): **Gate 1b Realism Check**: Should Gate 1b require certified `ECPF-SCBO` to beat *uncertified* `Full-R-SAAS-SCBO` (which cheats safety with `40–67%` false certification!) on early AUC, OR should `Full-R` remain a safety-failure contrast while `ECPF-SCBO` aims to beat BOTH `Certified-Full-R` (on BOTH anytime AUC AND terminal profit!) AND `Certified-Fixed-Low-r-Verify` AND beat uncertified `Full-R` on feasible terminal utility / safety-penalized AUC?
3. **Final Unambiguous Verdict** — Please end with ONE exact tag:
   - `STRATEGIC_VERDICT: ITERATE_C1_MECHANISM_UPGRADE` (with exact mathematical & algorithmic recipe for `c1_qual_v2` AND exact pass criteria), OR
   - `STRATEGIC_VERDICT: KILL_C1_ADVANCE_C3` (if Candidate 1 has a structural ceiling for top-venue impact and we should archive Candidate 1 cleanly and move immediately to Candidate 3: Streaming Recertification & Switching-Aware Selective Re-Optimization).
