# Round 8 Triage Decision — `code_stage_complete = true` (`paper4-code-release-v1-20261214`)

**Date:** 2026-12-14  
**Project:** Paper 4 (`MetaPrior_FourPillars`) — *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*  
**Target Venue:** *Operations Research*  
**Frozen Science Commit:** `fceb0cc16f372409a094aada56deffe818d939b8`  
**Release Closure Commit (pre-signoff):** `94e05cfcf7c688f8fc8e65fa50ec2fdb47213486`  

## 1. Dual-Model Convergence & Final Code-Stage Verdict

| Review Tier | Independent Reviewer & Artifact | Verdict |
|---|---|---|
| **Tier 1 (Local Code / Replay / Manifest)** | `Codex gpt-6.3-astra @ ultra` read-only (`02e_codex_pass_study3.md`, `02f_codex_replay_audit.md`, `02h_codex_manifest_pass.md`) | **`PASS (P0=0)`** across Study 3 freeze, full 32-shard replay (`475,136` regret bits, `87/87` sampled choices, `30/30` exact rational Lemma 4 scores, `489/489` tests), and release manifest |
| **Tier 2 (Deep Scientific Adjudication)** | `ChatGPT Web 6.3 Astra Pro (max)` (`03_web_diagnosis.md`, `attachments/Paper4_R8_Ruling.md`) | **`VERDICT: PASS (release-blocking P0=0)`** — **`code_stage_complete = true`**, **`next_stage = paper-writing-relay`**, **`confirmation_release_ready = false`** |

**Decision:** **ACCEPT & CLOSE CODE STAGE.** Zero further code modifications, cluster executions, seed extensions, or confirmation runs are authorized or needed. All three frozen producer digests (`320e4ad9...c972`, `92847d38...39ce`, `cb8a5f34...adbb`) and the permanent 78-class / 390-template MMLIB100 confirmation seal remain strictly immutable.

## 2. Adopted Mandatory Manuscript Drafting Boundaries (`Paper4_R8_Ruling.md` `P0-W1..P0-W5`)

Every boundary below is locked into `docs/code_stage_release_manifest.md` §8 and `workflow/ROADMAP.md` for immediate enforcement in `paper-writing-relay`:

1. **`P0-W1` (Keep $\rho=1$ Theorem 3 Crossing Brackets Strictly Separate from $\rho=0.9$ Interior Point)**:
   - Analytical brackets $2 \le H^\star_{\mathrm{menu}} \le 156$ and $27 \le H^\star_{\mathrm{cube}} \le 220$ apply at **$\rho=1$**.
   - At the pre-registered interior point **$\rho=0.9$**, equation (32) yields cube lower bounds of `0.069959` at $H=220$ and `0.098813` at $H=256$, both below fixed transfer risk `0.108946`; never suggest unrestricted transfer superiority is certified at those horizons for $\rho=0.9$ (correcting the loose final clause in Round-8 `01_handoff.md` §2.1; `code_stage_release_manifest.md` already separates them accurately).
   - Note that the named cube point crossing $\rho^\star = 1.0649$ lies outside $[0, 1]$.
2. **`P0-W2` (Preserve Analytical vs. Named Direct Frontier Distinction)**:
   - Use distinct notation throughout: $r_A = R_A / \Delta$ and $d^*_{\mathcal Q}(C) \le d^{\mathrm{named}}_{\mathcal Q}(C)$.
   - Empirical primary proves superiority over the best **named** menu controls (minimum simultaneous gain $\ge 0.282385$ gap units); one feasible unrestricted direct winner (`cube_greedy_sign_balance = 0.038574`, minimum simultaneous loss $\ge 0.055697$) disproves dominance of the fixed archive rule at that interior point; Theorem 3 proves superiority over **every** admissible direct policy within its certified regimes.
   - Note that direct probes change while the final menu remains fixed; the 10× ratio compares named controls without claiming a causal attribution to geometry alone.
3. **`P0-W3` (Preserve Statistical Denominators & Non-Independence)**:
   - Explicitly disclose the 240-row advance grid composition: `90` named-policy comparisons + `90` analytical menu comparisons + `60` exact two-group equivalences coded unresolved. Report `48 / 77 / 115` descriptively (reused outer draws, not 240 independent experiments; `16,384` outer draws per stochastic risk).
   - Delayed-access payback (`[3, 3]` named, `[3, 4]` analytical) applies specifically at $p A_{\mathrm{off}} = \Delta$, $M=48, L=128, \rho=0.9$ (charging archive price once across $C=32$).
   - Zero-error archive decoder check (`0/256` at $M=48$ and $M=12$) is labeled strictly as implementation verification only.
4. **`P0-W4` (Preserve Negative Evidence, Audit Transparency & Numerical Limitation Disclosure)**:
   - Keep Phase-0.5 lattice gate failure, spectral retirement, failed MMLIB100 dev gate (`0/17`), permanent exclusion of all 390 confirmation templates, superseded 4-field draft wiring disclosure + 5-field official freeze, and transparent preservation of `02c`'s original `FAIL` & disposition (recording `P0-R1..P0-R9` accurately as unresolved numerical limitations of the separate `theory_ext.py` utility — e.g., `R3` loses the complement of a rational $\rho$ close to 1 — outside the frozen fixed-grid decimal Study 3 producer; no general-purpose numerical certification claim).
5. **`P0-W5` (Keep the Three Studies' Outcome Measures Strictly Separate)**:
   - Study 1: Gaussian VaR regret and variance-estimation error; Study 2: normalized project makespan CVaR level; Study 3: gap-normalized CVaR regret. Never pool or imply direct numerical comparability.

## 3. Approved *Operations Research* Manuscript Architecture (For `paper-writing-relay`)

- **Working Title**: *When Is a Simulation Archive Worth Acquiring? Replication Design under Sign and Scale Uncertainty*
- **Contribution Hierarchy**:
  1. **Theorem 3** — Constructive two-sided acquisition economics.
  2. **Theorems 1, 1B, and 1C** — Non-commuting replication-design regimes.
  3. **Theorem 2 and Proposition 2** — Sign-reversal protection and advance vs. delayed acquisition accounting.
  4. **Study 3** — Observation-geometry reversal at the pre-registered interior point.
  5. **Studies 1–2** — Design validation and MMLIB100 operational boundary / negative case.
  6. **Proposition 1, Lemma 4, and Appendix A** — Supporting statistical results (with detailed numerical analysis & auxiliary derivations placed cleanly in the Electronic Companion).
