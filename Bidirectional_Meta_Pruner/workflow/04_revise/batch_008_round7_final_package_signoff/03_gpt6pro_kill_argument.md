YAML

`p0_count: 0
p1_count: 1
submission_ready: false
or_desk_reject_risk: low
new_experiments_required: false`

**Hold submission for one reviewer-package correction.** All four counterexamples from Round 6 now fail as intended. Round 7’s broader claim that the verifier checks *every displayed Study 1 cell* still fails for Table 1. The pristine manuscript values agree with the sealed evidence.

| Round-7 check | Status | Verification at 13b23c8e |
| --- | --- | --- |
| **1 · Optimized Python** | **CLOSED** | The verifier contains zero AST Assert nodes. Twelve altered-input tests each raised ValueError and exited 1 under ordinary and optimized Python, for **24/24 expected failures**. Clean runs produced eight CSVs and six figures in both modes. |
| **2 · Arm and archive membership** | **CLOSED** | Duplicating Cold-Start in place of CS-Cold, deleting an arm from a split dictionary, and removing Archive 1 from EC.11 each caused failure. |
| **3 · Table 2 paired degrees of freedom** | **CLOSED** | All eleven primary and four secondary paired contrasts use 48 observations and compare their 47 degrees of freedom with the sealed records. Changing a primary or secondary df to 1 caused failure. |
| **4 · Study 1 cell-by-cell verification** | **OPEN** | The EC.4 threshold, EC.5 287/288 count, and EC.7 LP-mean mutations now cause failure. The clean run reproduces $p=0.4419$. The verifier still accepts changes that contradict displayed Table 1 cells. |
| **5 · Read-only execution and anonymity** | **CLOSED** | --verify-only passed on a read-only package without creating outputs or a Matplotlib cache. The new manifest digest matches. Exactly 12 filename substitutions account for the entire manifest diff, all 2,131 content digests are preserved, and the four requested identifier scans returned zero hits across all 23 package files. |

**The sole P1 is Table 1 on p. 31 and the corresponding verifier at lines 823–876.** On separate disposable copies, ordinary --verify-only exited **0** and reported a complete Study 1 pass after each of these changes:

| Table 1 cell | Sealed value | Altered value accepted |
| --- | --- | --- |
| Panel A, Dynamic-Coupled vs. Neural-120, first-arm mean | 6.60904026 s | 16.609 s |
| Panel B, Nearest-Context vs. Cold-Start, one-sided $p$ | $1.19465\times10^{-36}$ | $0.5$ |

**Minimal fix.** Check the first-arm mean in all six Panel A rows. In Panel B, complete the checks for the Nearest-Context vs. Cold-Start arm means, the three printed one-sided $p$-values, and the three percentage reductions. Use scipy.stats.t.sf on the unrounded $t$ and degrees of freedom for the tiny probabilities, and compare any available full-precision stored $p$-value as well. The pristine calculations give the printed $7.5\times10^{-32}$, $9.8\times10^{-32}$, and $1.2\times10^{-36}$. [Pinned Table 1 verification code](https://github.com/erzhu419/KG_op/blob/13b23c8e1b49b21951874eb9299513ca09654074/Bidirectional_Meta_Pruner/replication_package/reproduce_all_tables_and_figures.py#L812-L876)

I matched both attachments and all 23 package files to the pin. The PDF and all 12 manuscript sources are byte-identical to Round 6, so the earlier 844-cell, theorem, format, and PDF-anonymity findings carry forward. The remaining fix is confined to the reviewer package. [Round 6 to Round 7 comparison](https://github.com/erzhu419/KG_op/compare/e6149cbdb2e7f56f2929f93d58902ba4f06176cb...13b23c8e1b49b21951874eb9299513ca09654074)
