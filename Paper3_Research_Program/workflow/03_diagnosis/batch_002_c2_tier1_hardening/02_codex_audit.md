Round 2 has two open P0 items. The qualification verifier accepted a receipt edit that changed the scientific score, and the Student-t density API did not reject non-finite `df`.

I verified `4fc4315` against `099d7835`. The committed blobs for `network_benchmarks.py`, `fnbo_arms.py`, and `workflow/ROADMAP.md` were unchanged.

| Item | Status | Verification |
|---|---|---|
| C2-P0-1 | **CLOSED** | Enforces the 60-shard matrix with unique seeds `0..9` and `B=50, n_init=15, t_warm=10, n_cand=384`. Recomputes the canonical jobs hash independently and labels valid custom cohorts `TEST_COHORT_NON_QUALIFYING`. `run_c2_qual_probe.py:617`, `:632`, `:665`, `:802` |
| C2-P0-2 | **OPEN** | Strict array validation, box bounds, all four simulator comparisons, and independent Phi parity are implemented. Cheap feasibility and qualification metrics still use reported values rather than replayed simulator values. `run_c2_qual_probe.py:123`, `:391`, `:401`, `:410`, `:416` |
| C2-P0-3 | **OPEN** | Receipt replay checks finite `(M, 3)` arrays, positive variances, causal indices, density and weights, cached slack parity, and the hold flag. The density API omits the finiteness check for `df`. `run_c2_qual_probe.py:427`, `:443`, `:460`, `causal_blanket_gp.py:492` |
| C2-P0-4 | **CLOSED** | Live, committed-tree, and archive digests matched across all 13 eligible Python files. Staging uploads the verified `git archive` extraction. `run_c2_qual_probe.py:221`, `:233`, `dispatch_c2_cluster.py:116`, `:175`, `:207` |
| C2-P1-1 | **CLOSED** | Invalid aggregation exits `2` without publishing. Collection stops on a failed `cd`, cleans its claim on ordinary failure, and verifies the checksum on download retry. `run_c2_qual_probe.py:941`, `dispatch_c2_cluster.py:350`, `:360`, `:388` |
| C2-P1-2 | **CLOSED** | Both creation paths refuse to overwrite an existing file, and `--use-total-cores` is removed. The fallback's content-publication caveat is noted below. `run_c2_qual_probe.py:190`, `dispatch_c2_cluster.py:297`, `:423` |
| C2-P1-3 | **CLOSED** | Both producer and replay accept minimum slack `>= -1e-10`. Tests cover the boundary and a value below it. `causal_blanket_gp.py:771`, `run_c2_qual_probe.py:460`, `test_c2_wiring_and_contracts.py:537` |
| C2-P1-4 | **CLOSED** | The brief states the exact hybrid-advantage bound, correctly scopes clean-node insulation, and gives `60/60 Safe-CB-FNSCBO runs` as a required gate, not a measured result. `01_literature_and_theory_brief.md:102`, `:106`, `:149` |

**Remaining findings**

- **P0 — Receipt values can change qualification scores within the replay tolerance.** In a deterministic receipt with the frozen trajectory dimensions, changing one reported `g_cheap` by `5e-13` flipped feasibility and raised accepted `A` from `0.176007` to `0.717399`. A separate receipt passed with recomputed `g_cheap = 1.5006e-12`, above the required `1e-12` ceiling. Enforce the ceiling on simulator output and compute qualification metrics from replayed outputs. `run_c2_qual_probe.py:401`, `:410`, `:416`
- **P0 — Non-finite `df` is accepted.** Both `df=NaN` and `df=+Inf` returned `[nan]` instead of raising `ValueError`. Frozen replay hardcodes `df=5.0`, so this is an API contract defect, not a demonstrated qualification bypass. `causal_blanket_gp.py:492`, `run_c2_qual_probe.py:452`
- **P1 — None.**
- **P2 — The exclusive fallback does not publish complete contents atomically.** `O_EXCL` prevents overwrite, but the final pathname is visible before the write completes. An interrupted write can leave a partial receipt. `run_c2_qual_probe.py:199`, `:204`

**Read-only tests.** Pytest passed 57 cases with warnings treated as errors. The read-only sandbox prevented the standard writable fixtures for 23 cases. I exercised 15 of those with in-memory fixtures and separately checked the CLI exit code, collection retry, and digest parity. No files were changed, no cluster jobs were submitted, and no multi-seed sweep was run.

TIER1_VERDICT: NEEDS_FIX