# R13 Verbatim 8-Item P2 Closure Tracker, P2-A First-Settlement Record & Non-Overtime Uncertified Forensics

*(Prepared per `Paper2_R10_code_stage_complete.md` §五 items 3–4 before drafting the upgraded *Operations Research* manuscript.)*

---

## 1. Exact Verbatim R13 8-Item P2 Tracking Matrix

Sources:
- ChatGPT `6.3 Astra Pro` R13 Final Review (`job_id=29839a2cf04e48d4`, `web_review_29839a2cf04e48d4.md`, lines 411–415): **5 items** (`R13-P2-1` to `R13-P2-5`).
- Gemini `Neon 高` R13 Final Review (`job_id=aed08b9014b04f9f`, `editor13.md`, lines 62–64): **3 items** (`R13-P2-6` to `R13-P2-8`).

| ID | Reviewer & Original Source Anchor | Verbatim R13 P2 Comment | Target Closure Location in Upgraded Manuscript / EC | Verification Criterion |
|---|---|---|---|---|
| **R13-P2-1** | ChatGPT `6.3 Astra Pro` (`web_review_29839a2cf04e48d4.md#L411`) | 第59页 补明同刻组内如何合并 incumbent 和下界，以及回放器仅处理规范化收据。协议对该细节的事前固定程度无法由本轮输入独立认证。 | **EC.3** (Certification & Replay Audit Protocol) + Replication README | Explicitly state that equal-timestamp events aggregate cumulative minimum verified incumbent upper bound and maximum valid lower bound before testing the first-certificate predicate, that the offline replayer verifies normalized receipts only (cannot independently certify earliest-event completeness or pre-specification of aggregation), and preserve this scope boundary cleanly. |
| **R13-P2-2** | ChatGPT `6.3 Astra Pro` (`web_review_29839a2cf04e48d4.md#L412`) | 第62页 加一句价格与异常参考均为单因素敏感性，未联合改变。可直接采用上述七胜反事实说明边界。 | **EC.2** (Prior R13 8-Block Study & Sensitivity Boundaries) | Explicitly state that the pricing-multiplier and inverted-reference sensitivity analyses are strictly **single-factor** checks that do not vary both simultaneously, and cite the exact algebraic joint counterfactual at $\lambda=0.01$ (where assigning $+1$\,s to blocks 0, 2, 4 would yield 7/8 wins on both contrasts with means $+0.4051$\,s and $+1.4881$\,s, 6 simultaneous wins, without claiming empirical occurrence). |
| **R13-P2-3** | ChatGPT `6.3 Astra Pro` (`web_review_29839a2cf04e48d4.md#L413`) | 第62页 可补充三个最大胜数共同达到的区间及两均值同时为正的区间，增强决策解释。 | **EC.2** (Prior R13 8-Block Study & Sensitivity Boundaries) | Report exact unrounded open interval $0.005364020 < \lambda < 0.015100987$ where all three maximum win counts `(5, 5, 4)` hold simultaneously (noting endpoints are non-winning ties on Block 3 vs. Whole and Block 6 vs. Grid), and exact interval $[0, 0.053179746)$ where both paired mean savings are strictly positive (while simultaneous 7-win feasibility is empty). |
| **R13-P2-4** | ChatGPT `6.3 Astra Pro` (`web_review_29839a2cf04e48d4.md#L414`) | 第63页 将先行假设写为“剥离固定最高值后，其余初始区间为 $[0,u_i]$”，避免读者先假定全部为零下端，又看到固定正值。 | **EC.1** (Proposition EC.3 / Shared Queries & Whole Head-Start) | State the hypothesis verbatim as: *"After removing the $v$ records pinned at the common maximum index $F$ (reducing $n' = n - v$, $k' = k$, $h' = h - v$), every remaining unpinned initial interval takes the form $[0, u_i]$."* |
| **R13-P2-5** | ChatGPT `6.3 Astra Pro` (`web_review_29839a2cf04e48d4.md#L415`) | 第61–63页 参考时间增长与验证规则、样本和执行条件同时改变，当前不能识别原因，维持现有克制措辞。 | **EC.2** (Prior R13 8-Block Study) | Maintain strictly restrained wording stating that the pilot-to-eight-block reference-time rise (`41.648 s` to `60.229 s` per record) co-varied with tighter flow verification, fresh sampling, and runtime load, and therefore cannot be attributed to hardware or any single factor alone. |
| **R13-P2-6** | Gemini `Neon 高` (`editor13.md#L62`) | 为第 60–61 页（`ec28`–`ec29`）的 Panel A/B/C 补充正式表格编号（如合并为 Table EC.16，将 `EC.10.3` 原表顺延为 Table EC.17）以便引用。 | **EC.2 / EC.4** (All EC tables formally numbered and cross-referenced) | Ensure **every** table and multi-panel exhibit across the entire upgraded main text and EC carries a formal sequential `\label{tab:...}` / `Table EC.X` number with zero unnumbered Panel A/B/C blocks! |
| **R13-P2-7** | Gemini `Neon 高` (`editor13.md#L63`) | 统一正文页眉（`Authors' names not included for peer review`）与附录页眉（`Authors' names blinded for peer review`）的匿名措辞。 | `main.tex` + `informs4.cls` / `\RUNAUTHOR` configuration | Verify both main-text and EC running headers display identical double-anonymous wording (inspect `informs4.cls` `\@runauthor` / EC header macro and check compiled PDF headers visually!). |
| **R13-P2-8** | Gemini `Neon 高` (`editor13.md#L64`) | 精简全稿 66 页体量：删除内部协议编号对照表 `Table EC.1`（p. 37 / `ec5`），并视目标期刊适当压缩 Study 1 叙述。 | **Full Manuscript & EC Restructure** | Delete internal protocol crosswalk `Table EC.1` completely; compress prior R13 Study 1 / Study 2 / 8-block foundation concisely into Section 4 motivation (~1 page) + EC.2 (~4 pages); strictly enforce **`<= 29` main pages (incl. title, figs, tables, refs)** and **`<= 24` EC pages** (`<= 53` total, down from 66!). |

---

## 2. Exact `P2-A` First-Settlement Documentation (Per `Paper2_R10_code_stage_complete.md` §一)

- **Observation**: Across all 6 stages (`18` shards total) of the sealed `v2.1-Single` confirmation cohort (`commit 966bc6a92fd6b9446f4857086036b4f7d9ee5f66`), `scheduleurm` recorded `51` total `dispatch_attempt_count` increments: `1` shard (`stage1-fit-sioux`, `t231876`) had `dispatch_attempt_count == 1`, while `17` shards across Stages 2–6 had `dispatch_attempt_count ∈ {2, 6}` with `retry_count == 0` and `finished_at == backend_finished_at`.
- **Root Cause & Forensic Proof**: `scheduleurm` increments `dispatch_attempt_count` before evaluating `wait_for_files` (`release.ok`). Forensic replay of `watcher.log.1 + watcher.log` across all 17 shards (`*_p2a_forensic_proof.json`) verifies the exact identity:
  `len(dispatch_cycle_prereq_blocks < mirror_release_mtime) + 1 == dispatch_attempt_count` (`33` wait blocks + `18` single launches = `51`), `len(task_launched) == 1`, `len(dispatch_cycle_launched) == 1`, `retry_count == 0`, `exit_code == 0`.
- **First-Settlement Path Disclosure (MANDATORY Honesty Boundary)**:
  - The tracked stage wrapper's terminal check (`v21_stage_ops.py#L948`, called on initial settlement at `#L1138`) strictly requires `dispatch_attempt_count == 1`, whereas re-verification of an already-settled physical ledger (`verify-stage` / `replay`) validates receipts directly.
  - Accordingly, we **NEVER** claim that all 17 shards auto-settled through the unmodified wrapper's initial-settlement check. Instead, after confirming single-launch / zero-retry execution via `watcher.log` forensic proof for each stage, Stages 2–6 were initially settled by invoking the frozen release `--finish` CLI (`settle_verified_p2a_stage.py`, archived in the replication package alongside all 5 `*_p2a_forensic_proof.json` files and raw task IDs `t231876`, `t231918–t231934`) and subsequently certified by full physical ledger replay through unmodified `v21_stage_ops.py` with `0` s billing residual.
  - All original `dispatch_attempt_count` integers (`51` total) are preserved verbatim and NEVER rewritten to `1`.
  - Historical `or_upgrade_v2` constraints (8 earlier records / failed shard 8 full cap `17,036` core-s retained verbatim in carry `38,739` core-s) are reported strictly separately from `v2.1-Single`'s single-launch execution.

---

## 3. Exact Non-Overtime Uncertified Forensics (`37/37` = 100% Traced from Archived Cluster Receipts)

Read-only inspection of all 448 archived target `.pkl` records on the cluster (`non_overtime_uncertified_forensics.json`, ZERO solver re-execution):
- Total `UNCERTIFIED` across `3,072` evaluations: `337` (`321` HiGHS + `16` SCIP).
- Total `overtime` (`return_wall_sec > 30.0`): `300` (`287` HiGHS + `13` SCIP).
- Remaining **non-overtime `UNCERTIFIED`**: **`37`** (`34` HiGHS + `3` SCIP).
- **100% (`37/37`) share one identical, verified numerical-audit mechanism**:
  - Every single one terminated with `status == "Optimal"`, `overtime == False` (`return_wall_sec <= 0.3656 s`), `terminal_verified == True`, `integrality_error == 0.0`, `outsource_total == 0.0`, `max_primal_violation <= 4.00e-11`, and exact `terminal_loss_bracket == [0.0, 0.0]`.
  - None was restricted-subproblem infeasible (outsourcing is always feasible in FC-MCNF).
  - Every single one failed the frozen zero-tolerance (`tol = 0`) restricted certification predicate (`L <= U` and `101*U <= 102*L`) solely because the solver's native restricted dual bound `L_raw` exceeded the independently recomputed primal objective `U_verified` by **`1.0` to `18.0` IEEE-754 ULPs** (`1.46e-11` to `5.96e-8`):
    - HiGHS `sndlib_abilene`: `7` targets `[0,2,3,5,12,13,23]` × 4 restricted arms (`Grid`, `Screened-Whole`, `UB-CRC-Grid`, `UB-CRC-Probed`) = `28` cases (`1–2 ULP`, `max(L-U) = 2.910e-11`).
    - HiGHS `sndlib_polska`: `2` cases on `Screened-Whole` (`1–2 ULP`, `max(L-U) = 2.910e-11`).
    - HiGHS `sndlib_pdh`: `1` case on `Screened-Whole` (`8 ULP`, `L-U = 5.960e-08`).
    - HiGHS `sndlib_geant`: `1` case each on `Grid`, `UB-CRC-Grid`, `UB-CRC-Probed` = `3` cases (`18 ULP`, `L-U = 1.310e-10`).
    - SCIP `sndlib_geant`: `3` cases on `Screened-Whole` (`2–6 ULP`, `max(L-U) = 4.366e-11`).
- **Reporting Integrity**: All primary scores remain strictly untouched under the frozen `tol = 0` preregistered contract (`6.5968 s` Abilene, `6.3196 s` pooled HiGHS `Screened-Whole`, `+2.9747 s` SCIP Geant DiD). This forensic proof replaces any unverified speculation with an exact mechanism illustrating Theorem 1(iv-c)'s discrete uncertified-penalty reversal!
