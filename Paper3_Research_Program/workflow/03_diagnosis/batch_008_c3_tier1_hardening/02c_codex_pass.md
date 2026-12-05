**`C3-P1-4` is closed.** In-memory regression tests confirmed that when the post-collection stat check raises, the CLI exits `2` and prints both the stat error and the primary `INVALID_COHORT` diagnostic. The primary exception remains the explicit cause, and no summary is published.

All 13 Candidate 3 files and `workflow/ROADMAP.md` match commit `1d971176535a4b42d04a6cad25fceb78fa5e313c` byte for byte. No files were written, no SSH hosts were contacted, and no cluster jobs ran.

TIER1_VERDICT: PASS