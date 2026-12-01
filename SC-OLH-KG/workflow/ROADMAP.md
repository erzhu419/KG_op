# SC-OLH-KG Research & Paper Roadmap (*Operations Research* `tier_s` — Plan B Upgrade)

- **Status**: `code_hub_plan_b_active` -> `paper-writing-relay` (Neon Plan B full surgical upgrade following independent Neon *OR* audit).
- **Core Thesis**: Certification-aligned search (`CA-TS` and `Cascade KG`) on zero-leakage public operational summaries with independent three-slot exact binomial certification.
- **Sealed Invariant (NEVER MODIFY)**:
  - `SC-OLH-KG/v2_or` execution snapshot SHA `fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b` MUST remain untouched.
  - All completed scientific cohorts, fees, and ledgers are preserved verbatim; all Plan B experiments write to brand-new artifact directories and execute strictly on `node001–node006` via `scheduleurm` (`vram=0`, `OMP/MKL/OpenBLAS=1`).
- **Plan B Code Hub Objectives (Eliminate Both Methodological Vulnerabilities)**:
  1. **Experiment B1 — Fair Single-Slot Control Suite (`scripts/run_plan_b_fair_single_slot.py` -> `SC-OLH-KG/paper_artifacts/v2_or_plan_b_fair_single_slot_v1/`)**:
     - **B1a (Frozen-$\mathcal{F}_N$ Fair Single-Slot Re-Nomination Replay, 172 streams)**: On exact archived `Cascade KG` terminal states ($\mathcal{D}_N$, $\mathcal{F}_N$), verify bit-for-bit reconstruction of archived `primary_policy`, then re-nominate a true single-slot primary for $(K=253, k^\star=6, \delta=0.05)$ and $(K=260, k^\star=7, \delta=0.05)$ using the exact safeguarded `a_0 >= 0.55` nomination rule against status-quo reference $J$ (without $J_1$ backup discounting), verify on exact paired `verification` streams, and audit on exact paired `audit_seed`s.
     - **B1b (Thresholded Closed-Loop Co-Designed Single-Slot KG, 344 cells = 172 streams $\times \{K=253, 260\}$)**: Re-run closed-loop co-designed single-slot KG with the exact same `a_0 >= 0.55` safeguarded primary nomination rule against $J$ (fixing the unthresholded handicap of the prior co-designed arm), enforcing strict `search -> verification -> audit` barriers.
  2. **Experiment B2 — `FACSIZE-Ext` Attribution & Stall Forensics (`scripts/run_plan_b_facsize_diagnostics.py` -> `SC-OLH-KG/paper_artifacts/v2_or_plan_b_facsize_diagnostics_v1/`)**:
     - Across the exact 24 paired `FACSIZE-Ext` networks $\times 2$ streams = 48 streams (verified via `_facsize_fingerprint` against `v2_or_rev13_exact_pairing_v1`):
       - **B2a (`Tightened-MarginalKG-p50`)**: Tightened marginal KG ($\alpha' = 0.01493995$) under identical prior & 3-slot verifier.
       - **B2b (`SingleSlotKG-Trace` & `CascadeKG-Trace`)**: Step-by-step telemetry (fallback trigger rate, zero-innovation/zero-KG step count, candidate movement from $x^{\mathrm{sq}}$, predicted `a_0` quantiles) isolating why `Single-slot KG` captured only `4.0%` of `Ref-400` vs. `19.9%` (`Cascade KG`) and `24.7%` (`CA-TS`).
       - **B2c (`SingleSlotKG-ColdTarget` & `CascadeKG-ColdTarget`)**: Archive-free cold-DCT target-only variants matching `CA-TS`'s initialization and target-only GP, cleanly separating warm-prior/deterministic-cost stall from multi-slot lookahead vs. posterior sampling.
  3. **Forensic Read-Only Grounding on `Latent NEI`**: Record exact archived configuration of `Latent NEI` (init, prior, summary, verifier) so §7.1 explains its `42/41/3` task-win parity vs. `Cascade KG` with 100% factual precision.
- **Plan B Paper Loop Objectives (Hand Off After `code_stage_complete`)**:
  1. De-legalese Abstract, Introduction (restore clean `$p = 0.017$` & negative signs, break 185-word run-on sentences), and Conclusion into crisp *Operations Research* prose; purge defensive engineering parentheses (`NumPy 2.2.6`, `verification-split metering patch`, 110-word §7.4 quadrature dump).
  2. Integrate B1 (`Table 6` fair frozen + thresholded co-designed single-slot controls), B2 (`FACSIZE-Ext` stall forensics & tightened-$\alpha'$), candid `Latent NEI` discussion in §7.1, and Theorem 1(a) small-$k^\star$ vs. Theorem 1(b) large-$K$ regime bridge.
  3. Fix visual/typography defects (`Table 5/7` font size match `\scriptsize`, `Algorithm 1` no longer splitting §4.2 numbered list, `Figure 1(b)` non-overlapping orange label).
  4. Full multi-track sign-off (`Codex read-only PASS` + `Gemini Web Neon Max` + `ChatGPT Web 6 Pro Max`).
