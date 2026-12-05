Please confirm the final two micro-fixes on pushed branch `paper3/ecpf-progressive-bo` commit `41e73a86123175f40b37b13702806df77d541ec1` (matching local files):
1. `workflow/ROADMAP.md` lines 39–40 no longer claim to "isolate pure" replication-policy effects (accurately states benchmarking under shared certified margins/batch schedule and Phase-2 audit ranks `1..10`).
2. `experiments/run_c1_qual_probe.py` lines 410–411 unconditionally require `arm.alpha_feas` and `arm.alpha_prune` to be present and match manifest (`atol=1e-15`), tested by `test_shard_alpha_bound_to_manifest` (deleting either key fails closed).

Confirm byte parity with `41e73a86123175f40b37b13702806df77d541ec1` and emit a short confirmation ending with `TIER1_VERDICT: PASS` (if 0 P0 / 0 P1 remain).
