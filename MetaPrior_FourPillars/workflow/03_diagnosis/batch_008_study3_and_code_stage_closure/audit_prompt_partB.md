# Independent Hostile Read-Only Audit — Round 8 Part B (Pre-Run Audit of Study 3 Protocol, Code, Controls, Leakage & Replay)

You are a hostile, zero-trust forensic auditor (`read-only` sandbox) auditing Study 3 BEFORE its single official cluster execution, against `workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/attachments/Paper4_R7_Ruling.md` (§§9–13, §15 items 4–5).

## Files to Audit
1. `docs/study3_preregistration.md`
2. `src/metaprior_study3/{__init__,protocol,controls,runner,summary}.py`
3. `scripts/{run_study3,summarize_study3}.py`
4. `tests/test_study3.py`

## Mandatory Forensic Checks (Attack Everything — Zero Blind Trust)
1. **Frozen-Package Isolation**: Verify `src/metaprior_study3/` has ZERO imports from `metaprior_var` or `metaprior_mmlib`, `metaprior_var.shards.source_digest()` is `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972`, and `metaprior_mmlib.dev_gate.producer_digest()` is `92847d382736886dbdd3433e07b9a287bc859a753abeb475702fa2b3404439ce`.
2. **Protocol Fidelity (`Paper4_R7_Ruling.md` §§9–13)**:
   - Exact constants: $K=D=128, d=256, b=0.4, B_t=32, B_s=256, r_s=8, n=32, a=3.5, T=112, M=48$ (+ $M=12$ reference), $L \in \{2,8,32,128\}$, $\rho \in \{0,.5,.75,.9,1\}$, $H \in \{1,4,16,64,256,\infty\}$, primary $(128, 64, 0.9)$ menu-only + unrestricted sensitivity.
   - Exact 29 stochastic risks: $3 \times 3 \times 3 = 27$ menu risks + $2$ cube risks at $(128, 224)$. Exact `matched_target_only` included in every comparison; all 3 menu rules included inside the unrestricted sensitivity class at $(128, 224)$.
   - Exact simultaneous Hoeffding half-width $\sqrt{\log(2 \cdot 29 / 0.05) / (2N)}$, clipping to $[0,1]$, minimum of respective endpoints, strict materiality `0.02` gap units (`d_lo - t_hi > 0.02`, `t_lo - d_hi > 0.02`), and check whether binary64 rounding of `transfer_bounds` at $M=48$ (`transfer_width ~ 7e-20`) could ever cause a decision/crossing bug!
3. **Random-Stream Hygiene, Zero Leakage & Zero Target-History Pooling**:
   - Inspect `protocol.py` (`philox`, `normals`, `probe_bits`, `make_menu`, `collapse_menu`, `delayed_reveal`) and `controls.py` (`CostedTargetOracle`) and `runner.py` (`_MenuStreams`, `_batched`, `_scalar`):
     - Does `philox(cell, draw, stream, start).random_raw(4 * size)[::4]` truly produce identical values to calling `start + t, size=1`? Check NumPy Philox counter advancing!
     - Does `delayed_reveal` genuinely prevent target/menu access before archive construction?
     - Can any policy inspect truth, future draws, or another policy's/deployment's history?
     - Check whether `make_menu` at `L=128` (`h = np.argsort(g)[h]; g = np.arange(D)`) preserves uniformity and independence from truth and matches `_replay_truth` (`np.arange(L) if L == p.D else p.pair_partition(L, cell, w)`)! CHECK THIS CAREFULLY!
     - Wait: also check `_truth(cell, draw, g)` when `L == 128`: in `make_menu`, `g` was set to `np.arange(D)` AFTER `h = np.argsort(g)[h]`, so `g[pair] = pair` — does that match `_replay_truth`? YES, check whether `chi_j(x_k) = 1 - 2 * 1{g(j) == h(k)}` still matches `query_cube` (`characters(x)[true_group]`) and `regret(choice, special, sign)`!
4. **Control Algorithms & Posterior Math**:
   - Verify `likelihoods`, `update_menu`, `update_cube`, `posterior`, `low_probabilities`, `_best`, `_adaptive`, `_finalists`, `greedy_signs`, `realize`, `_batch_menu`, `_batch_greedy`!
   - Check EVERY tie-break rule (`TIE = 1e-14`, `SIGN_TIE = 1e-15`), untested-group handling, budget truncation (`C < L`, odd `C`), scalar-vs-batched exact equivalence, and `cube_greedy_sign_balance` tie-bit consumption!
5. **Summary, Economics, Replay & Tamper Resistance**:
   - Inspect `summary.py` (`_crossing`, `_economics`, `_delayed`, `_advance`, `lemma4_table`, `render_report`) and `runner.py` (`replay_shards`, `producer_provenance`, `archive_map_scores`, `decoder_check`) and `scripts/summarize_study3.py`.
   - Look closely for edge cases: `H = inf` economics, `G <= 0` payback, `L = 2` zero slope & `D_menu` vs `basis="exact_equivalence"`, `PRODUCER_MANIFEST.json` handling when `.git` exists vs absent, `summarize_study3.py --verify-only` tamper detection, and `archive_scales(m)` (`(-1)^0` vs `(-1)^1` convention).
6. **Run Tests**: Run `pytest -p no:cacheprovider -q tests/test_study3.py` (read-only) and verify all unit tests are genuinely testing behavior (not tautologies).

## Required Output Format
Classify every real defect strictly as `P0` (mathematical/statistical error, leakage/pooling flaw, replay/provenance loophole, protocol violation, or real code bug), `P1` (minor edge-case/clarity gap), or `P2` (cosmetic). End with an explicit verdict line:
- `VERDICT: PASS (P0=0)` if zero P0 defects remain, OR
- `VERDICT: FAIL (P0=<count>)` listing exact file/line fixes needed.
