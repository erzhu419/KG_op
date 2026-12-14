# Round 2 Revision & Triage Log (`batch_002_r2_p0_closure_and_full_class_sep`)

## Dual-Track Results
1. **Track B (`Codex gpt-6.3-astra @ ultra`, strictly read-only)**:
   - Initial Round 2 audit (`02_codex_verify.md`): 5 P0 + 16 P1 (caught Study 2 EC.5 wording drift, Proposition 4(b) false sub-0.02 label + derived Gaussian mixture-reference capacity bound `< 0.037` -> `d*_cube(80) > 0.135`, Abstract 206 TeXcount words, custody phrasing, finite-$H$ quantifier, and 27 inward-rounded EC.3 upper limits).
   - Fixed all 21 findings + Figure 4(a) backslash escape; re-verified (`02b_codex_reverify.md`: 19/21 closed, caught 2 residuals: `3,328 calls at 832 off-menu sites` and outward `> 0.11488360`); fixed both residuals and achieved final Codex read-only sign-off (`02c_codex_signoff.md`): **`P0_COUNT: 0`, `P1_COUNT: 0`, `VERDICT: PASS`**.
2. **Track A (Blind *Operations Research* 3-Referee Panel + AE, `ChatGPT Web 6.3 Astra Pro` max, `03_web_review.md` & `attachments/Paper4_R2_Review.md`)**:
   - **ALL THREE Round 1 scientific P0 blockers (`P0-01`, `P0-02`, `P0-03`) OFFICIALLY CLOSED.**
   - Verdict upgraded from `major_revision` to **`minor_revision` (`P0_COUNT: 1`, `P1_COUNT: 5`)**.
   - Single remaining P0 (`R2-P0-01`): INFORMS Policy 13.8 AI-assistance disclosure in Acknowledgments (name tools and analytical assistance in Proposition 4 + independent verification).
   - Five bounded P1 polish items (`R2-01..R2-05`):
     - `R2-01`: 13-interval conditional Jensen certificate (`0.036799`, `0.036331 < 0.037`) for mixture-reference KL in EC.2 (already fixed `> 0.11488360` after sending bundle!).
     - `R2-02`: Replace "optimized direct rule" at `L=2` with "feasible equal-allocation rule using raw sums of squares" (noting 32-call single-group LR rule achieves `0.056513 < 0.059943`), tighten Study 3 pairing/greedy/horizon/scope disclosures in Section 6 & EC.5.
     - `R2-03`: Refine Study 1 wording (15/32 at `r_s=4`, 14/32 at `r_s=8`, 11/32 vs 20/32 at `B_s=64, r_s=16`; separate top-8 screen from MAP; tighten Section 8 & Table EC.4 tail-identification phrasing).
     - `R2-04`: Fix event-driven C99 scheduler terminology (not serial SGS), add exact MMLIB100 duration law `G_i, D_i` to EC.5, clarify 5,529,600 timing-calibration + 614,400 warmup + 1,612,800 tuning calls, refine Proposition 3(a) fixed-means/folds/weights condition (`832 off-menu sites` already fixed!).
     - `R2-05`: Adopt crisp text-only OR-compliant Abstract (zero math symbols, <= 195 words) & accessible notation-free Introduction opening, strip residual procedural/AI scars, simplify Table 5 to a single outcome column with study-specific units (zero empty metric cells, still zero cross-study pooling), update Data/Code Availability with concrete anonymous ZIP instructions, and recover ~1 page of main-body headroom (<= 29 pp).
   - **Bonus analytical upgrade independently verified via `Paper4_R2_Bounds.py` (100% PASS)**:
     - Full optimized-archive separation at `(48, 128, 64, 224, 0.9)`:
       `d*_cube(224) < 0.052389 < 0.074134 < a*_cube <= a*_menu <= r_A(0.9) < 0.108946 < 0.330899 < d*_menu(224)` (material gap `> 0.021745 > 0.02` over EVERY archive-assisted rule, even with unrestricted target probes!).
3. **Awaiting Parallel Tier-S Mode B3 Kill-Argument (`MetaPrior-FourPillars-code-gpt`, `job_id: 418b8bb78a8a4d53`)**: Will fold all Kill-Argument findings together with `R2-P0-01`, `R2-01..R2-05`, and the verified `a*_cube` strengthening into Round 3 final convergence pass.
