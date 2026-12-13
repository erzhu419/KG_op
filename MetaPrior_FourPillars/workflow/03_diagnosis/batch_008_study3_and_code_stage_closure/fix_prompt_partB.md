# Neon Surgical Harness Prompt — Round 8 Part B Repair (Clear ALL 6 P0 + 5 P1 from `02b_codex_audit_study3.md`)

Read `workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/02b_codex_audit_study3.md` completely first. Every control's core math, Philox addressing, 29-risk family, and rational Lemma 4 table PASSED; this surgical repair eliminates ALL 6 P0 defects (`P0-1` through `P0-6`) and ALL 5 P1 defects cleanly before official cluster execution.

## Strict File Whitelist & Frozen-Digest Guardrails
- **ONLY edit these 9 Study 3 files**:
  1. `MetaPrior_FourPillars/docs/study3_preregistration.md`
  2. `MetaPrior_FourPillars/src/metaprior_study3/__init__.py`
  3. `MetaPrior_FourPillars/src/metaprior_study3/protocol.py`
  4. `MetaPrior_FourPillars/src/metaprior_study3/controls.py`
  5. `MetaPrior_FourPillars/src/metaprior_study3/runner.py`
  6. `MetaPrior_FourPillars/src/metaprior_study3/summary.py`
  7. `MetaPrior_FourPillars/scripts/run_study3.py`
  8. `MetaPrior_FourPillars/scripts/summarize_study3.py`
  9. `MetaPrior_FourPillars/tests/test_study3.py`
- **HARD ZERO-TOUCH BAN**: Do NOT touch `src/metaprior_var/*`, `src/metaprior_mmlib/*`, `docs/theory_proofs_v1.md`, `tests/test_theory_proofs.py`, `workflow/*`, `data/*`, or launch the full 16,384-draw experiment locally. Zero imports from `metaprior_var` or `metaprior_mmlib`.

## Exact Fixes Required

### 1. P0-1 — Separate Smoke/Test vs Official Random Namespaces & Execution Mode Binding
- Change `philox(cell, draw, stream, index=0, *, mode="smoke")` (and `generator`, `normals`, `probe_bits`, `pair_partition`, `make_menu`, `delayed_reveal`, `run_cell`, `archive_sample`, `decoder_check`) to accept an explicit `mode` strictly validated in `{"official", "smoke"}` (default `"smoke"` for helper calls in tests, explicit `"official"` ONLY when `smoke=False` in official runs!).
- Include `mode` directly in the SHA-256 address array:
  `address = json.dumps([STUDY_ID, mode, cell, int(draw), stream], separators=(",", ":"))`
  This guarantees 100% cryptographically disjoint keys between `"smoke"` and `"official"`, AND 100% disjoint from the pre-audit 4-element draft address!
- Bind `mode` (`"official"` vs `"smoke"`) into BOTH shard records AND `code_check.json` (`smoke_code_check.json` when `smoke=True`, `code_check.json` when `smoke=False`!), and REJECT any `mode != "official"` record during official replay!
- Document this 5-field mode-separated address in `docs/study3_preregistration.md` AND explicitly disclose that the pre-audit local wiring check ran under the superseded 4-element draft address prior to introducing mode separation, so zero official draws have been evaluated before the frozen cluster run.
- In `tests/test_study3.py`, NEVER evaluate real official draws (`mode="official"` on the real study): verify official-mode gates using mocked evaluators or separate test paths, and assert `philox(..., mode="smoke")` != `philox(..., mode="official")`!

### 2. P0-2 & P0-3 — Independently Anchored Pre-Outcome Freeze Manifest & Fail-Closed Production/Replay Gate
- Design a clean, non-circular pre-outcome freeze manifest workflow directly in `runner.py` and `scripts/run_study3.py` + `scripts/summarize_study3.py`:
  - Add `build_freeze_manifest(num_shards, *, python_version=None, numpy_version=None, scipy_version=None, approved_hosts=None)` and `write_freeze_manifest(path, ...)`:
    - Requires clean checkout (`git_dirty is False` and `_valid_revision(git_commit, False)`)!
    - Records exact `study_id`, `mode="official"`, `protocol_sha256`, `study3_producer_digest`, `git_commit`, `git_dirty=False`, `python_version`, `numpy_version`, `scipy_version`, `num_shards`, `n_draws=16384`, `check_draws=256`, `risks=p.RISKS`, `alpha`, `materiality`, `family_size`, `approved_hosts` (default `["node001", "node002", "node003", "node004", "node005", "node006"]`), `run_manifest_sha256`, and outer `checksum` (`_digest(...)`)!
    - Exposed via `scripts/run_study3.py --freeze-manifest <path> --num-shards 32 [--python-version ...] [--numpy-version ...] [--scipy-version ...]` (allowing cluster runtime versions to be queried & locked before running!).
  - **Fail-closed official production (`run_shard(..., smoke=False, manifest_path=...)` and `run_code_check(..., smoke=False, manifest_path=...)`)**:
    - Official mode (`smoke=False`) REQUIRES `--manifest <path>` (raises `ValueError` if missing!).
    - BEFORE opening a single draw or touching any evaluator, validate:
      1. Manifest checksum & exact allowed schema valid; `mode == "official"`; `git_dirty is False` and valid `git_commit`.
      2. Live `producer_provenance()` matches manifest's `study_id`, `protocol_sha256`, `study3_producer_digest`, `git_commit`, `git_dirty is False`, `python_version`, `numpy_version`, `scipy_version`!
      3. Current `socket.gethostname().split(".")[0]` is in `manifest["approved_hosts"]`!
    - Reject immediately on ANY mismatch before any draw runs!
  - **Fail-closed official replay (`replay_shards(in_dir, *, smoke=False, manifest_path=None)`)**:
    - Official mode (`smoke=False`) REQUIRES `manifest_path` (`--manifest <path>` in `scripts/summarize_study3.py`)!
    - Validates manifest checksum, exact schema, `mode == "official"`, `git_dirty is False`, valid `git_commit`, AND checks current checkout's `study_id`, `protocol_sha256`, `study3_producer_digest` match the manifest!
    - Validates EVERY shard (`0..num_shards-1`) and `code_check.json` against the **manifest's** `provenance`, `num_shards`, `n_draws`, `mode`, and `run_manifest_sha256` (NEVER trusting `shard_00000.json` to self-assert `git_commit` or runtime versions!).
    - Preserves `freeze_manifest_sha256` and exact full-record SHA-256 receipts (`input_checksums`) of every input shard and `code_check.json`!

### 3. P0-4 & P0-5 — Immutable Attempt & Failure Retention + Exact Strict Schema Validation (Zero Tamper Loopholes)
- **Attempt & Failure Retention (BOTH `run_shard` AND `run_code_check`)**:
  - Before starting evaluation in BOTH `run_shard` and `run_code_check`, reserve an immutable attempt lock/record (e.g., atomic exclusive write of `attempt_<shard_or_check>.json` OR write an initial `status="in_progress"` / `failed_draws=expected_draws` record exclusively, and atomically replace on completion or exception — wait: even cleaner, reserve the target record atomically with `exclusive=True` as `status="in_progress"` BEFORE opening the first draw, so even a `SIGKILL`/OOM leaves an unreleasable incomplete attempt record on disk that blocks silent overwrite/retry! On normal completion atomically replace with `status="completed", failed_draws=0`; on exception atomically replace with `status="failed", failed_draws=remaining_draws, completed_draws=..., failure=repr(error)` and re-raise! And if the target path ALREADY exists at startup, immediately raise `FileExistsError` so no silent retry can ever overwrite an existing/failed/interrupted attempt!).
  - Apply this EXACT same pre-reservation + failure-retention protocol to BOTH `run_shard` and `run_code_check`!
- **Exact Schema & Tamper Rejection (`P0-5`)**:
  - Validate the **exact set of keys** (`set(record.keys()) == EXPECTED_KEYS`) on EVERY shard record, `code_check.json` (and `smoke_code_check.json`), and freeze manifest! Reject ANY unexpected, contradictory, or missing field!
  - For `code_check.json`: require `status == "completed"`, `failed_draws == 0`, `mode == ("smoke" if smoke else "official")`, `code_verification_only is True`, `n_draws == CHECK_DRAWS`, exact 2 result rows (`M=48`, `M=12`) with exact expected keys, AND compute its receipt hash over the **COMPLETE validated record** (not a 3-field projection!).
  - Add exact regression tests proving: (a) an exception in `run_code_check` persists a failed attempt record that official replay rejects; (b) adding `"failed_draws": 256, "failure": "test error"` (even with refreshed checksum!) to `code_check.json` is immediately rejected by `replay_shards` and `--verify-only`; (c) coherent first-shard synthetic provenance substitution (`git_commit="abcd"`, `numpy_version="unverified"`) is rejected by official replay!

### 4. P0-6 & P1-4 — High-Precision `Decimal` Analytical Certification & Conservative Outward Rounding
- In `src/metaprior_study3/summary.py`, implement high-precision `Decimal` (working precision `>= 60` digits) evaluation for ALL analytical quantities that enter strict decisions, continuous crossing thresholds, and integer payback boundaries:
  - Compute exact `F_{k,k}(e^{-2b})` for odd $k$ (including $k=15$ for $e$ and $k=95$ for $H=1$, and general odd $k$ via the exact finite trigonometric recurrence $I_m(z) = ((m-1)I_{m-2}(z) - \sin z \cos^{m-1} z)/m$ with $z = \arcsin(\tanh b)$ — or exact high-precision Beta CDF / rationalized recurrence — cross-verified against SciPy `fdtr` to 15+ digits!).
  - Compute `archive_error_bound_dec(M)`, `matched_target_only_dec(L)`, `transfer_bounds_dec(L, rho, M)`, `half_width_dec(n_draws)` in 60-digit `Decimal`!
  - Preserve full-precision `Decimal` endpoints internally when evaluating:
    - `decision(...)` (strict `d_lo - t_hi > Decimal("0.02")` and `t_lo - d_hi > Decimal("0.02")`, preserving the full $6.86 \times 10^{-20}$ width at $M=48$ without binary64 collapse!);
    - `_crossing(...)` (`point`, `lower`, `upper`, `material_gain_above`, `material_loss_below` with conservative outward rounding when emitting floats/strings: round lower bounds DOWN and upper/gain-above bounds UP in binary64 using `math.nextafter` if needed — OR store exact rounded-outward floats AND full-precision string representations where strict boundary certification matters! Crucially: verify the exact audit regression case `(L=32, M=48, H=64, C=224, errors=7860/16384, rho=0.06843509085574635)`: the conservative decision MUST be `"unresolved"`, and the reported `material_gain_above` MUST be strictly greater than `0.06843509085574635`, i.e., rounded conservatively UP to `>= 0.06843509085574635276...` -> `0.06843509085574636` in float!!);
    - `_economics(...)` integer payback boundaries (`payback_weak`, `payback_strict`) computed in exact `Decimal` so `0.3 - 0.2 = 0.1` gives exact `payback_weak = 10` (NOT `11`!), and conservative outward bounds for earliest vs latest payback!
  - Add BOTH exact audit regressions (`L=32, M=48, errors=7860, rho=0.06843509085574635` AND `0.3 vs 0.2` payback = 10) to `tests/test_study3.py`!

### 5. Remaining P1 Fixes (`P1-1`, `P1-2`, `P1-3`, `P1-5`)
- **P1-1 (`controls.py` floating-point drift on identical menu histories)**:
  - Track exact per-group sufficient statistics `(counts[m], sum_y2[m])` (plus totals `total_n`, `total_y2`) for ALL menu controls (both scalar and batched)!
  - Notice that up to an additive constant shared across ALL $2L$ hypotheses:
    - Total log-likelihood of $(j, +1)$ relative to the all-high baseline is:
      `delta_plus[j] = counts[j] * b - 0.5 * sum_y2[j] * (exp(b) - exp(-b))`!
    - Total log-likelihood of $(j, -1)$ relative to the all-low baseline is:
      `delta_minus[j] = -counts[j] * b + 0.5 * sum_y2[j] * (exp(b) - exp(-b)) = -delta_plus[j]`!
    - And the shared offset between the all-low baseline (`s=-1`) and all-high baseline (`s=+1`) is:
      `baseline_diff = total_n * b - 0.5 * total_y2 * (exp(b) - exp(-b))`!
    - Check that algebra!!
      - $\ell_{\mathrm{low}}(y) - \ell_{\mathrm{high}}(y) = b - \frac{1}{2}y^2(e^b - e^{-b}) = b - y^2\sinh b$!
      - So for $(j, +1)$: `log_post[0, j] = delta_plus[j]` (subtracting common `total_n * (-b/2) - 0.5 * total_y2 * exp(-b)` from EVERY entry of `log_post`!).
      - For $(j, -1)$: every call EXCEPT calls to group $j$ gets $\ell_{\mathrm{low}} - \ell_{\mathrm{high}}$, so `log_post[1, j] = baseline_diff - delta_plus[j]`!
    - Verify: any two groups with identical observations have **LITERALLY BIT-FOR-BIT IDENTICAL** `counts[m]`, `sum_y2[m]`, `delta_plus[m]`, `log_post[:, m]`, and `q[m]` (`0.0` difference instead of `1.42e-14`)! Add the exact audit regression test (`L=8, C=224`, natural order, all responses `= 3.0` -> MUST return group `0`, NOT group `5`!) for both scalar and batched!
- **P1-2**: Qualify Python closure isolation wording accurately in `controls.py` docstring & `docs/study3_preregistration.md` (fixed policies respect oracle isolation; behavioral tests verify zero dependence on truth/unqueried draws, without claiming Python runtime sandboxing against malicious custom code).
- **P1-3**: In `scripts/summarize_study3.py`, NEVER auto-flip to smoke mode when `smoke_shard_00000.json` exists! Require explicit `--smoke` for smoke runs, and require `--manifest <path>` for official runs!
- **P1-5**: Document zero-based source indexing $s = 0, \dots, M-1$ ($\lambda_s = \exp[0.5 (-1)^s]$, giving $e^{0.5}, e^{-0.5}, \dots$) explicitly in `docs/study3_preregistration.md` and test literal first values `[math.exp(0.5), math.exp(-0.5)]` in `tests/test_study3.py`.

## Verification Before Returning
1. Run `pytest -p no:cacheprovider -q tests/test_study3.py` (100% PASS, zero official draws evaluated!).
2. Run a `--smoke --run-code-check` + `summarize_study3.py --smoke` + `--verify-only` end-to-end check in a temp directory (and remove temp dir!).
3. Verify BOTH frozen digests (`320e4ad9...c972` and `92847d38...43ce`) match verbatim and zero imports from `metaprior_var` or `metaprior_mmlib`.
4. Print new `protocol_sha256()`, `study3_producer_digest()`, and exact `tests/test_study3.py` pass count!
