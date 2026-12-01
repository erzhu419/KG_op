# Paper Round 7 Audit Triage & Closure Log (Round 8 Final Seal)

- **Round 7 Audited Snapshot**: `13b23c8e1b49b21951874eb9299513ca09654074` (`paper/` unchanged from `e6149cb`)
- **Round 7 Verdicts**:
  - **Codex `read-only` (`gpt-6.2-sol`)** (`02_codex_verify.md`): **`p0_count: 0, p1_count: 0, verdict: pass`** (read-only `--verify-only` & `-O` pass, 0 AST asserts, 29/29 in-memory mutations rejected, 0 anonymity leaks across 23 files, 2,131 verbatim digests, `paper/` empty diff).
  - **ChatGPT Web `6 Pro` Max** (`03_gpt6pro_kill_argument.md`, `240.9 s`, `model_downgrade_suspected: false`): `p0_count: 0, p1_count: 1, or_desk_reject_risk: low` — closed 4 of 5 checks (0 asserts / 24/24 `-O` failures, exact arm & archive sets, Table 2 `df=47`, read-only & 0 anonymity leaks), flagging only missing first-arm mean (`6.609`) in Table 1 Panel A and stored full-precision one-sided $p$-values / % reductions in Table 1 Panel B.
- **Round 8 Fix Applied (`reproduce_all_tables_and_figures.py` only)**:
  - Table 1 Panel A (all 6 rows): checks `pooled_capped_mean_dynamic == 6.609` and `stats.t.sf(T_stat, df=df_nu)` consistency.
  - Table 1 Panel B (all 4 rows): checks both arm means (incl. `Nearest-Context vs. Cold-Start` `5.414 / 12.154`), all 3 percentage reductions (`57.7%, 56.1%, 55.5%`), and all 3 stored full-precision one-sided $p$-values (`7.525e-32`, `9.824e-32`, `1.195e-36`) cross-checked with `stats.t.sf`.
  - Verified 12/12 negative controls under `PYTHONOPTIMIZE=1 python3 -O -B` (including `11_t1a_dyn_mean_16p609` and `12_t1b_nn_cold_p_0p5`), 0 AST asserts, 0 leaks across all 23 files.
