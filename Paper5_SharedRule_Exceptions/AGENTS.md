# Paper 5 Execution Policy (`Paper5_SharedRule_Exceptions`)

1. **Cluster Compute Policy (Inherited from `KG_op/AGENTS.md`)**:
   - All meaningful multi-process simulation, Study 1 phase-diagram sweeps, Study 2 multi-echelon perishable inventory DES campaigns, and Monte Carlo FWER checks run via `scheduleurm` on `node001–node006` (CPU-only `vram=0`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
   - Local execution is strictly limited to editing, deterministic unit/contract tests (`pytest -W error`), small analytical proof verifiers, and lightweight Phase 0 timing/observability pilots.

2. **Strict Portfolio & Data Isolation**:
   - `Paper5_SharedRule_Exceptions/` is a completely standalone Operations Research package with **ZERO** runtime imports from `SC-OLH-KG`, `Bidirectional_Meta_Pruner`, `Paper3_Research_Program`, `MetaPrior_FourPillars`, or `Assumption-Agent`.
   - NEVER touch Paper 4 frozen science (`fceb0cc1`) or any of the 78 reserved MMLIB100 confirmation classes.
   - NEVER touch `Assumption-Agent` frozen branches (`feat/hegel-2d-hybrid @ 21613ce22`, `feat/hegel-2d-bprr @ ebff6555f`).

3. **Scientific & Engineering Non-Negotiables**:
   - **Zero-LLM Core**: Phases 0–2 spend `$0` live LLM calls; the entire OR paper must stand independently without LLMs. Any optional Phase 3 proposer study obeys the mandatory `gpt-6.3-astra` model floor (zero `gpt-6.2-astra`).
   - **Zero Artificial Slowness**: Never pad DES runtimes with artificial sleeps, redundant loops, or inflated batch sizes; always include fast-instance negative controls.
   - **Durable Archival**: Mirror all committed manifests, audit bundles, and experiment ledgers to `/home/erzhu419/.local/state/kg-op/paper5-archive/`.
   - **English-Only Artifacts**: All code, comments, proofs, roadmaps, prompts, and audit dossiers are strictly in English.
