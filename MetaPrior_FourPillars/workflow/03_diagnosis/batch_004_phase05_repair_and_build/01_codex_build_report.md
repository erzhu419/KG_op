Implemented the Phase-0.5 repair and falsification suite covering P0-01 through P0-09, including skew correction, repaired covariance models, conserved mask priors, mandatory controls, theory, provenance, and paired inference.

### Verification

| Check | Result |
|---|---:|
| Original Phase-0 tests, unchanged | 114 passed |
| New Phase-0.5 tests | 31 passed |
| **Total** | **145 passed in 24.12 s** |
| Smoke runner | 2.580715 s |
| Smoke summarizer | 1.315659 s |
| **Total smoke wall time** | **3.896374 s** |

Both smoke commands exited successfully, generating three shards covering eight representative cells.

### Deliverables

- [Study runner](scripts/run_phase05_study.py)
- [Summarizer](scripts/summarize_phase05.py)
- [Experiment implementation](src/metaprior_var/phase05.py)
- [Smoke JSON summary](/tmp/phase05_smoke_check/phase05_summary.json)
- [Smoke Markdown report](/tmp/phase05_smoke_check/phase05_report.md)

Correction for the original build (P2-4). Holm adjustment applied to 21 primary contrasts across three challengers and seven controls. The five adverse-regime checks per challenger used separate pointwise bounds. Smoke data gave **NO DECISION**. Fresh confirmation blocks 32–63 remained unexecuted.

One interpretation caveat is documented in the report. The specified three-state full-Q versus diagonal-Q comparison changes both covariance and slope calibration.

**Isolation verified.** Phase-0 scripts, existing tests, and `shards.VERSION = 2` remain intact. Git status shows no stray temporary or cache files and no edits outside `MetaPrior_FourPillars/`. Pre-existing workflow changes were preserved.
