VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 1
P2_COUNT: 1

| Item | Status | Verification |
|---|---|---|
| P1-R4 | CLOSED | Fixed-mask and global binary proof branches are correctly separated. |
| P1-R5 | CLOSED | All three outward-rounded severity bounds and 0/590 calibration predictions verified. |
| P1-R6 | CLOSED | All four generator changes passed in-memory mutation tests. |
| P1-R7 | PARTIAL | Baseline replication passes, but adversarial controls expose remaining coverage gaps. |
| NEW P1 | CLOSED | Both ZIPs contain no author-linked commit SHA, `source_commit`, or identifying metadata. |
| P2-R2 | CLOSED | Both occurrences correctly mark 0.05168 as approximate. |
| P2-R5 | PARTIAL | Coverage caps corrected. Rounded values retain misleading precision labels. |
| P2-R6 | CLOSED | Historical boundary correctly marked approximate. |

### Remaining issues

**P1-R7 — Verifier coverage.** Negative controls correctly rejected mutations across all 16 DiDs, 24 scenario means, 32 prefixes, 37 inversion signs and integer ULP distances, six stage seals, five theoretical checks, and 17 golden table digests. However, the verifier still reported success for these independent mutations with refreshed manifests:

- A recorded 2.25 ULP distance when the exact distance was 2 (`verify_replication.py:138`).
- A duplicate receipt replacing a distinct target, and a receipt marked overtime.
- An individual GOOD grade changed to BAD and a corrupted UB-CRC terminal bracket.
- An incorrect per-graph scenario difference.
- An invalid 11,000-byte PDF (`verify_replication.py:254–255`).

The original data independently reconcile. All 17 tables match byte-for-byte, and all four figures match after excluding creation timestamps. `main.tex:85` supports reproduction, but `ec5_provenance.tex:39` and `README.md:7` still overstate verification coverage.

**P2-R5 — Precision wording.**

- `sec1_intro_lit.tex:14` calls `7996.551956` unrounded. The actual value is `7996.551955752075`.
- `sec5_empirical_results.tex:35` labels `0.145531` raw. The actual value is `0.14553100437042304`.

**Six of eight items closed.** The audit was entirely read-only. No files were modified.