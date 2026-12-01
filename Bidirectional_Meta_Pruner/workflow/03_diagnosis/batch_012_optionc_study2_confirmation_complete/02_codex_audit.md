## Verdict

**`blocked`** — the cohort-level checks agree with the sealed records and reported statistics, but the requested end-to-end audit cannot be completed from the specified compact evidence alone. In particular, the exact break-even cost allocations were not established, and the block files do not retain the full event streams needed to independently reconstruct discovery times or verify B0 trigger chronology.

**`p0_count: 0`** confirmed defects; **`p1_count: 0`** confirmed defects. These counts exclude the unresolved verification gaps; they do not mean the audit passed.

| Check | Result | Evidence and limits |
|---|---|---|
| **1. Ledger and paid hours** | **Verified, with wording qualification** | All 229 admissions settled; `active = {}`; all 229 settlements have matching, uniquely identified receipts and matching charges. Receipt sums: **44.926026427389836 paid hours** and **35.32481333432435 item hours**. Maximum discrepancy from the global summary is **1.42×10⁻¹⁴ h**. The 60-hour cap is satisfied. The failed shard retained **0.6739 h**, exceeding its **0.6738888889 h** reservation; its retry settled `ok` for eight items, and blocks 32–39 carry the locked gate ID. The gate records targets untouched before lock. The commit diff has no `src/` changes; besides operational runner changes, it also changes a test and the protocol addendum, so “only constants changed” is not literally true at the file level. |
| **2. Grid, seeds and seal** | **Verified** | All **288** blocks match the canonical index, archive, target identity, split, seed, gate and ten-arm set; no target seed falls in the specified dev range. All **527 sealed JSON files** parse without NaN/Inf tokens. All **2,131 manifest-listed files** match SHA-256; the one additional file in the mirror is its `SHA256SUMS.txt`. The four external compact files match their sealed copies. |
| **3. Statistics** | **Verified from stored block endpoints; discovery-event reconstruction blocked** | Recomputed primary and optimistic endpoints from first certificate receipts, all split/arm aggregates, capped discovery floors, safety counts and Clopper–Pearson intervals. Maximum discrepancies: endpoint **0**, aggregate/floor **0**, CI **0**. Recomputed all paired and Welch t-tests, IUT maxima, Holm adjustments and four secondary t-tests: max absolute discrepancy **3.55×10⁻¹⁵** for t, **8.33×10⁻¹⁶** for p, and **1.42×10⁻¹⁴** for other checked numerical fields. Discovery statistics use the *stored block discovery times*: complete incumbent event streams are not present in those JSONs. Bootstrap results were not independently recomputed. |
| **4. Service cost and break-even** | **Blocked** | Stage-2 diagnostics contain recorded service totals, but the requested arm-specific `C_full`, `C_inc` and break-even table could not be independently established from the compact summaries and runner alone. The runner does not emit that table, and cost allocation and comparator choices need an auditable definition and supporting item-level accounting. |
| **5. Failure modes and B0** | **Counts verified; trigger chronology blocked** | All requested BAD and AMBIG counts match. The two MMCN corridor failures are blocks **55, 56**; their B0 runs report `ood_triggered=true` and no certificate. The cost-shift failure is block **64**; B0 reports a **GOOD deterministic full-domain** certificate at **4.020435 s**, with no trigger. B0 has **0/288 BAD** in each family. The stored flag supports the reported mechanism, but the absent event streams prevent independent verification of the trigger inequality and its timing. |
| **6. Study 1 untouched** | **Partially verified** | Git reports no working-tree changes to matching tracked Study 1 files and no matching changes between the two specified commits. This does not establish historical byte-for-byte immutability of ignored or otherwise untracked sealed data without a separate Study 1 baseline manifest. |

## Confirmatory and secondary tests

The independently recomputed Holm-adjusted one-sided p-values are:

| Hypothesis | IUT maximum p | Holm-adjusted p |
|---|---:|---:|
| `H_III_1` | 5.583755364×10⁻¹² | 1.116751073×10⁻¹¹ |
| `H_III_2` | 1.389278880×10⁻⁷ | 1.389278880×10⁻⁷ |
| `H_III_3` | 1.649422777×10⁻¹² | 4.948268332×10⁻¹² |
| `H_cross` | 6.682654562×10⁻²¹ | 2.673061825×10⁻²⁰ |

All four reject under the specified t-based Holm procedure. The two Welch interaction components have `(t, df, p)` of **(12.9464, 83.7031, 5.5049×10⁻²²)** against CS-Warm and **(12.7336, 76.6498, 6.6827×10⁻²¹)** against nearest context.

For the four prespecified secondary contrasts, the one-sided p-values are **1.6544×10⁻¹⁰**, **0.34609**, **5.5702×10⁻⁵**, and **3.5584×10⁻⁷**, in the order requested. The uncalibrated-LP contrast therefore does not establish a speed advantage.

## Break-even table

No exact break-even value is asserted without the missing cost basis and allocation evidence.

| Family | Arm | Archive 0 `N_BE^full / N_BE^inc` | Archive 1 `N_BE^full / N_BE^inc` |
|---|---|---:|---:|
| MMCN_P1 | OptSet-Coord-EB | Unverified | Unverified |
| MMCN_P1 | OptSet-Coord-Equiv | Unverified | Unverified |
| MMCN_P1 | Witness-Coord-EB | Unverified | Unverified |
| MMCN_P1 | CS-WarmLocPred | Unverified | Unverified |
| MCNF_B | OptSet-Coord-EB | Unverified | Unverified |
| MCNF_B | OptSet-Coord-Equiv | Unverified | Unverified |
| MCNF_B | Witness-Coord-EB | Unverified | Unverified |
| MCNF_B | CS-WarmLocPred | Unverified | Unverified |

Against Cold-Start’s observed ID `Y_primary`, all four MCNF arms have negative mean savings in **both** archives. That rules out a positive-savings break-even against that particular comparator, but does not determine a table using an unspecified comparator or service-parity rule.

For the manuscript, describe inference as applying to **48 target clusters averaged over two archives**, not 96 independent ID observations; OOD has **12 targets per archive**. The Holm t-tests are approximate, while the four secondary contrasts are descriptive. The cross-family test establishes a **profile interaction**, not general superiority across problem families. Distinguish zero observed BAD from zero risk, qualify OOD results as shift-specific, and do not attribute B0’s observed outcomes to a fully verified trigger mechanism without event-level evidence. Finally, do not report break-even counts until the full versus incremental cost definitions, comparator and service tier are fixed and independently checked.