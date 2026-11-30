# Paper Loop Round 1 — *Operations Research* (Tier-S) Deep Soundness Review & Hostile Kill-Argument Request

- **Project**: `Bidirectional_Meta_Pruner` (Paper 2 — continuing our full project history in this thread!)
- **GitHub Branch & Pushed Commit**: `https://github.com/erzhu419/KG_op/tree/ca501c2df8779d112fb942dc7fede08f56e353ca/Bidirectional_Meta_Pruner/paper` (`paper2/bidirectional-meta-pruner`, commit `ca501c2d`)
- **Attached Manuscript**: `main_round0.pdf` (35 pages total: 26 pages main text + 3 pages References = 29 pages main manuscript under INFORMS `informs4.cls [opre,dblanonrev]` + 6 pages Electronic Companion EC.1–EC.6).

## What Happened Since Round 8 (Key Context for Continuity)

1. **All 4 Round-8 Zero-Recompute Reporting Fixes (`R8-P1-1..4`) Closed & Pushed** (`a09fe922`, `experiments/phase1b_tracka_v2_reporting_addendum.json`).
2. **Bounded `<= 6 core-hours` Path 2A Step 2A-0 Native Dev Gate Executed & Hard-Stopped (`40535d3a`, `experiments/path2a_dev_gate_summary.json`)**:
   - Executed 4 ex-ante native CFLP grids × 12 fresh disjoint instances (`48/48`, `2.8157 / 6.0 core-hours`, ZERO `YA`/`NN` peeking):
     - `G1`: `(36,72,32, gamma=1.35, lambda_F=2.5, xi=0.01)` — pure LP gap `0.21%` (max `0.36%`), `12/12` cold global 2% $\le 30$\,s;
     - `G2`: `(36,72,32, gamma=2.20, lambda_F=2.5, xi=0.01)` — pure LP gap `0.81%` (max `1.30%`), `13.0/18` pairs 1-open, `12/12` cold & warm global 2% $\le 30$\,s, `999` nodes at 180\,s;
     - `G3`: `(24,48,32, gamma=2.20, lambda_F=5.0, xi=0.01)` — pure LP gap `0.96%` (max `1.23%`), `12/12` cold & warm global 2% $\le 30$\,s (`4.96s`), `2,942` nodes at 180\,s;
     - `G4`: `(36,72,32, gamma=2.20, lambda_F=5.0, xi=0.01)` — pure LP gap `0.60%` (max `0.87%`), `10.3/18` pairs 1-open, `11/12` cold / `12/12` warm global 2% $\le 30$\,s, `1,131` nodes at 180\,s.
   - **Hard Stop Honored**: Because the pure continuous LP relaxation gap stayed `< 1.30% << 2.0%` on all 48 instances (`0/4` grids passed), we did NOT hunt a 5th/6th grid and did NOT launch a 100h Path 2A confirmation.
3. **Full *Operations Research* (Tier-S) First Complete Draft Compiled (`main_round0.pdf`, commit `ca501c2d`)**:
   - Integrates the entire verified package cleanly as a unified methodological, theoretical, and preregistered diagnostic *Operations Research* manuscript (Theorems 1–4 + complete EC.1 proofs + 6 counterexamples + 11,520-run Phase 1B confirmation + 48-instance LP-tightness structural root-cause study + honest Track B/C cross-domain boundaries + honest demarcation from Paper 1 *Certification-Aligned Search* & Clarke–Stellato ICML 2026 & Cheng–Basu ICML 2026).

## Requested Audit (Hostile *Operations Research* Tier-S Standard + Kill-Argument)

Please inspect the attached rendered `main_round0.pdf` (and the pushed LaTeX source at commit `ca501c2d` if helpful) with **zero mercy**:
1. **The 200-Word Hostile Kill-Argument**: Write the single strongest, sharpest 200-word rejection paragraph a senior *Operations Research* Area Editor / Referee #2 would write to kill this submission right now (focusing on theoretical depth, tautologies, non-redundancy/proof gaps, OR contribution weight under the negative dynamic verdict, positioning vs.\ Clarke–Stellato ICML 2026 / Maragno et al. OR 2025 / Paper 1, and framing honesty).
2. **Mathematical & Proof Soundness Audit (Theorems 1–4 & EC.1 Proofs)**: Check every hypothesis, quantifier, edge case (e.g., Theorem 2 non-redundancy & predictor conditions, Theorem 1 attainability/measurability & PAC binomial domination, Theorem 3 Wald identity & rejection conditions, Theorem 4 dual-bound invalidation & $B_0$ pathwise floor). Flag any hidden gaps, overstatements, or weak links.
3. **Scientific Framing, Positioning & Claim Calibration Audit**: Check whether ANY claim in Abstract, Sections 1–8, or EC still overclaims, drifts into defensive audit-report tone, contradicts sealed Phase 1B / Round-9 / Track B–C findings, or leaves an avoidable vulnerability against *Operations Research* editorial standards.
4. **Actionable Upgrade Roadmap**: Tell us the highest-leverage theoretical, structural, and expositional upgrades (zero fabricated data; zero unapproved cluster reruns) that would maximize the manuscript's chance of surviving *Operations Research* peer review (or explicitly tell us if any claim requires tightening or reframing).
5. **Structured Closing YAML Block**: Include `verdict`, `p0_count`, `p1_count`, `new_direction_proposed`, `disagreement_status`, `goal_achieved`, and itemized `p0_items` / `p1_items` with exact page/section/theorem anchors.
