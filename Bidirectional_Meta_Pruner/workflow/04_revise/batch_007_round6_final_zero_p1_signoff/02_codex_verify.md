p0_count: 0  
p1_count: 3  
verdict: needs_targeted_fix

Audited commit `e6149cbdb2e7f56f2929f93d58902ba4f06176cb` read-only. The theorem and numerical blockers are closed. Replication and anonymity still block sign-off.

1. **P1 · Read-only execution.** The exact `python3 replication_package/reproduce_all_tables_and_figures.py --verify-only` command exited **1**. The eager figure import makes Matplotlib require a writable cache before argument parsing. With only that unused import stubbed in memory, the verifier passed its existing assertions, including all 13 Table 2 estimates, \(t\)-statistics and relative \(p\)-value checks, all archive ID means, and all 229 receipts. The `+1.0 s` perturbation failed the component assertion. The 2,131 duplicate lines failed the pinned digest check and, with that check isolated, the unique-path assertion. [Verifier](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/replication_package/reproduce_all_tables_and_figures.py:31)
2. **P1 · Fail-closed coverage.** The verifier accepted deletion of EC.11 Archive 1 and deletion of a required EC.5 Nearest-Context record. The Study 1 checks cover all 10 EC.3 arms and all eight EC.6 rows, but skip displayed quantities such as EC.3 crossovers and EC.6 epoch-zero certification rates. EC.4 and EC.7 receive aggregate checks. The 144-target comparison independently reproduced \(p=0.4419\). [EC.11 archive loop](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/replication_package/reproduce_all_tables_and_figures.py:647) · [Study 1 checks](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/replication_package/reproduce_all_tables_and_figures.py:778)
3. **P1 · Anonymity.** The committed manifest exposes internal scheduler hostnames in **12 paths**. An ignored local `__pycache__` file also embeds an absolute account path and would leak it if the working directory were packaged wholesale. The final PDF has blank author metadata and zero embedded files. [Manifest](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/replication_package/data/study2_execution_SHA256SUMS.txt:7)

**Theorem 4(b) closed.** The remark matches the \(10^{-12}\) calibration and callback gap checks and the \(10^{-9}\) terminal deterministic check. It gives the callback guarantee at \(\epsilon+10^{-12}\) and the combined marginal false-stop bound \(\alpha\) at \(\epsilon+10^{-9}\), with the stated exchangeability, common-prefix and IEEE-754 ratio-rounding qualifications. [Remark](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/03_theory_and_contracts.tex:160) · [Terminal check](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/src/baselines/conformal_early_stopping.py:1166)

**Numerical reconciliation closed.** Sealed records reproduced every displayed numeric data cell in EC.9–EC.11, including all 13 archive-specific ID corrections and the full-precision results displayed as **4,771.6** and **5,688.9**. [Electronic companion tables](/home/erzhu419/mine_code/KG_op/Bidirectional_Meta_Pruner/paper/sections/09_electronic_companion.tex:299)

| Table | Maximum absolute discrepancy at printed precision |
|---|---:|
| 1 | 0 |
| 2 | 0 |
| 3 | 0 |
| EC.8 | 0 |
| EC.9 | 0 |
| EC.10 | 0 |
| EC.11 | 0 |

**OR format passed.** The final PDFs match by SHA-256. There are 30 counted main pages, 11 EC pages, 31/31 bibliography entries cited, zero `$` characters in §1, and 194 abstract words with hyphenated terms split. No `main.log` was present.