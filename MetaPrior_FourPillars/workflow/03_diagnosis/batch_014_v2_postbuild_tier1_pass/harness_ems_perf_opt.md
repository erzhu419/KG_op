# Neon Surgical Performance Optimization Harness — Track 1 NYC EMS (`shift.c`, `simulator.py`, `data_custodian.py`)

You are executing an **equivalence-preserving performance optimization** (`gpt-6.3-astra @ ultra`, `workspace-write`) in `/home/erzhu419/.local/state/kg-op/paper4-v2-sivar-race` (branch `paper4/v2-sivar-race`). Respond strictly in **English**.

## 0. Hard Context & Profiling Evidence
- On real NYC EMS data (`node004`), single-core `run_ems_phase0.py --stage g0` exceeded **130 minutes**!
- Cluster `cProfile` proved **`99.3%`** of simulation time is inside `metaprior_ems/shift.c` (`EMSEvaluator._day`):
  - On `mutual_aid=True` (32 good policies × 8 keys): `339.5 shifts/s` (`0.722s / 0.754s` inside `_day`).
  - On `mutual_aid=False` (32 good policies × 8 keys): dropped to `79.4 shifts/s` (`3.198s / 3.223s` inside `_day`), and collapses by **50×–200×** on space-filling policies (1 unit in a high-demand zone + `~200` blocked queued calls × `~250` idle units in other zones scanned linearly on every single event tick!).
  - In addition, `data_custodian.load_staged()` takes **`40.9 seconds`** on every shard startup re-parsing 24 immutable gzipped CSVs, and `_validate_model()` re-scans ~5M float64 array elements on every `eval_batch()`.

## 1. Strict Allowed File Whitelist & Zero-Drift / Zero-Scientific-Change Contract
- **Allowed edits ONLY**:
  - `MetaPrior_FourPillars/src/metaprior_ems/shift.c`
  - `MetaPrior_FourPillars/src/metaprior_ems/simulator.py`
  - `MetaPrior_FourPillars/src/metaprior_ems/data_custodian.py`
  - `MetaPrior_FourPillars/tests/test_ems_g0.py`
- **FORBIDDEN (ZERO edits)**:
  - Do NOT touch ANY file in `src/metaprior_sivar/`, `src/metaprior_hedging/`, `src/metaprior_var/`, `src/metaprior_mmlib/`, `src/metaprior_study3/`, `paper/`, or `src/metaprior_ems/g0_audit.py` / `phase0.py` / `inference.py` / `menu_and_features.py`.
  - **ZERO scientific / numerical drift**: Every simulated shift (`wait` array and all 15 `stats` metrics including `HASH`, `TRAVEL`, `DRAIN`, `DIVERTS`, `MOVES`, `SPILLS`, `ORDINARY`, `OVERRIDES`, `OFFLOADS`, `OFFLOAD_WAIT`, `PEAK`, `WARM_*`, and `retry_count`) MUST remain **100% bit-for-bit identical (`np.array_equal`, `max_abs_diff == 0.0`)** to the Python `_reference` engine in `simulator.py`!
  - Preserve `blocks = 20` initial road clock horizon in `simulator.py` so `retry_count` and `test_long_drain_suffix_conservation` remain 100% identical!
  - Preserve ALL confirmation custody guards (`year >= 2024 -> PermissionError`), ALL SHA-256 manifest checks, ALL `deadline_ns` partial-call timeout checks, and ALL ABI bounds checks in `shift.c`.

## 2. Exact Algorithmic Optimizations Required

### A. `src/metaprior_ems/shift.c` (Primary Target: `>= 5x` speedup on `mutual_aid=True`, `>= 40x` speedup on `mutual_aid=False` overloaded shifts!)
Implement **bit-for-bit identical** O(1)/O(Z) dispatch indexing inside `shift()`:
1. **Separate stationary idle units vs. moving idle units** (with lazy landing flush at `now`):
   - Maintain a per-zone (`Z = 24`) binary min-heap (keyed by `unit_id`) of **stationary idle units** (`!v->busy && v->land <= now`) located at zone `z = v->dest`, plus a compact array `moving_ids[]` of **moving idle units** (`!v->busy && v->land > now`, with `moving_pos[u]` for O(1) removal).
   - At the start of the dispatch phase (and inside `review()`), flush any unit in `moving_ids` with `v->land <= now` into `stat_heap[v->dest]` in O(log U).
   - Because all stationary idle units at zone `z` have identical `leg = 0` and identical `eta = road[od(z, zone)]`, **ONLY the minimum-ID stationary unit (`stat_heap[z][0]`) at each non-empty zone `z` can ever win the `(eta < best || (eta == best && id < best_id))` tie-break**!
   - Thus for `aid == 1` (`mutual_aid=True`), each dispatch scans **at most 24 zone heap roots + `moving_count` moving units** instead of all `U` (~300) free units!
   - And in `review()`, selecting the donor unit at zone `z` (which previously scanned all `U` units for the lowest `u` with `!v->busy && v->dest == z && v->land <= now`) simply pops `stat_heap[z][0]` in **O(log U)**!
2. **Eliminate catastrophic $O(Q \cdot U)$ scan under `aid == 0` (`no_mutual_aid`)**:
   - Note that when `aid == 0`, `review()` is never called, units return only to `v->home`, and a free unit is eligible for an incident in `zone` **ONLY if `v->home == zone`** (and `!reserve || idle[v->dest] > active[Z+v->dest]`).
   - Maintain **per-home-zone free lists** `home_free[Z]` (`home_free_cnt[Z]` and `uint32_t home_free_mask` where bit `z` is set iff `home_free_cnt[z] > 0`) — updated in O(1) on unit free/busy and rebuilt once right after `rebase()` at `t = SHIFT`!
   - For `aid == 0`, maintain **per-(severity, zone) FIFO queues** `q_head[SEGMENTS][Z]`, `q_tail[SEGMENTS][Z]` (or track `uint32_t q_zone_mask[SEGMENTS]` alongside per-zone queues, preserving exact incident-index order within `(s, z)`!). Wait: check whether changing cross-zone dispatch order within the same `(now, severity)` when `aid == 0` can affect `stats[HASH]`!!
     - **CRITICAL CHECK**: In `stats[HASH] = ((int64_t)stats[HASH]*1009 + (int64_t)(i+1)*481 + (int64_t)best_id*Z + src) % 2147483647`, **`stats[HASH]` IS ORDER-DEPENDENT ACROSS INCIDENTS DISPATCHED AT THE EXACT SAME `now` AND SAME SEVERITY `s`!!**
     - Therefore, if `aid == 0`, **preserve exact FIFO incident order across zones within severity `s`**, AND use `uint32_t eligible_mask = home_free_mask & q_zone_mask[s]` (plus `home_free_cnt[zone]` per incident)!
     - Specifically:
       - Track `int q_zone_cnt[SEGMENTS][Z]` and `uint32_t q_zone_mask[SEGMENTS]` (bit `z` set iff `q_zone_cnt[s][z] > 0`).
       - For `aid == 0`, before walking `head[s]`, check if `(home_free_mask & q_zone_mask[s]) == 0`: if ZERO, **skip the entire severity `s` queue in O(1)** (Wait: check `timeout` for `s > 3`!! Even if `home_free_mask & q_zone_mask[s] == 0`, a blocked ordinary call `s > 3` with `now < at + 600` sets `timeout = min(timeout, at + 600)` — WAIT: if `home_free_cnt[zone] == 0`, then at `at + 600` it STILL cannot dispatch unless a unit in `zone` becomes free! Wait: setting `timeout` affects whether an extra empty tick happens at `at + 600` which could advance `ticks` for `deadline_ns`, or if `at + 600` triggers `now >= 3600*blocks`! Actually for `aid == 0`, since `q_head` is ordered by arrival `at`, the **earliest** `at` in `head[s]` with `now < at + 600` is the first un-expired call, OR even simpler: track the minimum `at + 600` or only skip when `s <= 3` OR when `reserve` cannot change eligibility, and when walking `head[s]` for `s > 3`, if `home_free_cnt[zone] == 0`, check ONLY `if (reserve && timeout > at+600) timeout = at+600;` in O(1) without touching ANY unit loop — OR EVEN BETTER, keep `head[s]` as a zone-indexed structure ONLY when `eligible_mask == 0` by checking the single head/earliest unexpired `at` in O(1), AND when `home_free_cnt[zone] > 0`, scan ONLY the tiny `home_free[zone]` list (usually 1–15 units instead of 300!) — AND for `home_free[zone]` stationary units, ONLY check `stat_home_heap[zone][0]` + moving units with `home == zone`!!).
     - Double-check: what if `home_free[zone]` is empty and `q_zone_cnt[s][zone] == 200` (all 200 blocked ordinary calls in zone `zone`)? If you keep a per-`(s, z)` queue AND a tiny 24-element loop to find the next incident with smallest `i` among zones `z` where `home_free_cnt[z] > 0` (exact same global incident order `i` as walking `head[s]`!!), then blocked zones with `home_free_cnt[z] == 0` are **NEVER WALKED AT ALL** (`O(24)` instead of `O(200)` per event!!), AND for `timeout` on `s > 3`, in each zone `z` with `q_head[s][z] >= 0`, the calls are sorted by non-decreasing `at`, so you only need to track the first call with `at + 600 > now` per `(s, z)` (just 1 pointer `reserve_ptr[s][z]` advancing monotonically!) -> **`O(1)` amortized per call TOTAL across the ENTIRE shift!!**
     - **STOP AND VERIFY THAT!** With `q_head[s][z]` + monotonic `reserve_ptr[s][z]`:
       - Exact incident dispatch order `(s, smallest i among eligible zones)` is **100% IDENTICAL** to walking `head[s]`!
       - Exact `timeout` is **100% IDENTICAL** to walking `head[s]`!
       - Exact `stats[HASH]`, `wait`, `DRAIN`, `TRAVEL`, `OVERRIDES` are **100% BIT-FOR-BIT IDENTICAL** to Python `_reference`!
       - And an overloaded 275-hour `no_mutual_aid` space-filling shift drops from **300,000,000 ops -> < 50,000 ops** (**`> 100×` faster!!**)!
3. **Carefully handle `rebase()` at `t = SHIFT`**:
   - Right after `rebase()` updates `v->home`, `v->dest`, `v->land`, `v->pending_home`, rebuild the stationary heaps, `moving_ids`, and `home_free` lists cleanly once at `t = SHIFT` (`O(U log U)`, happens only ONCE per shift!) so there is zero risk of stale index state across the shift-change boundary.
   - Similarly, on `pending_at` landing (`v->pending_home >= 0` and `v->land <= now`), keep stationary/moving structures 100% synchronized!

### B. `src/metaprior_ems/simulator.py` (Zero-Drift Validation Caching)
- In `_assemble` (`data_custodian.py`), make the immutable NumPy arrays on `EMSData` read-only (`arr.flags.writeable = False`) so they cannot be accidentally mutated.
- In `simulator.py`, keep `_validate_model(data)` 100% strict: validate every time if ANY array is writeable or not yet cached; cache validated read-only array identities `(id(arr), arr.ctypes.data, arr.shape, str(arr.dtype))` (using a small bounded cache or `WeakKeyDictionary` / `WeakValueDictionary`? Note NumPy arrays aren't weakref-able, so use a tiny bounded dict or validate once inside `_assemble`? No, tests construct modified `EMSData` via `replace(model, ...)` — so check `id(arr)` + `arr.ctypes.data` + `arr.shape` + `not arr.flags.writeable` ONLY for arrays whose parent object is kept alive or better yet: store a frozen `_validated_arrays` tuple or cache keyed on `(data.travel_seconds.tobytes()[:64], ...)`? Even simpler and 100% bug-proof: add a module-level `WeakKeyDictionary`? `EMSData` is a `@dataclass(frozen=True)` which DOES support weakrefs if `__slots__` isn't set! Verify `weakref.ref(data)` works on `EMSData`! If `data` is in `_VALIDATED_MODELS` (a `WeakKeyDictionary`) AND all its checked arrays are read-only (`not a.flags.writeable`), skip re-scanning the 5M floats in O(1)! Any `replace(model, ...)` creates a brand-new `EMSData` object that is NOT in `_VALIDATED_MODELS`, so `test_invalid_model_rejected_before_native_dispatch` still validates and rejects it immediately!).

### C. `src/metaprior_ems/data_custodian.py` (SHA-256-Verified Binary Staging Cache)
- Keep EVERY custody check (`guard_year`, `roads_sha256`, every monthly `_check(file_path, manifest)` SHA-256 verification of `.csv.gz` and `.json`).
- After `_check()` verifies all required files and hashes for `_load_through(directory, through)`, compute a cache key `sha256` from:
  - `CACHE_VERSION` string, `through.isoformat()`, `roads_sha256`, `FIT_END.isoformat()`, and the sorted list of `(month, info["sha256"], info["audit"])` across all months up to `through`.
- Check `Path(directory) / ".cache" / f"staged_{through.isoformat()}_{cache_key[:16]}.pkl"` (only if it exists and its embedded `cache_key` matches identically!).
- If cache miss, run the exact existing `_load_through` computation, then atomically write the cache file (catching `OSError`/`PermissionError` silently so read-only directories still work cleanly!).
- Verify `load_staged(dir, through_year=2022)` returns **100% identical** `EMSData` (same `audit`, same `days`, same `travel_seconds`, same `source_vintage` SHA-256) on both cold and warm loads, AND verify tampering with any `.csv.gz` or `roads.json` immediately misses/rejects as before!

## 3. Mandatory Verification & Benchmark Report
1. Run the FULL test suite:
   `pytest -p no:cacheprovider -q MetaPrior_FourPillars/tests/`
   ALL existing 132 tests MUST pass!
2. Add comprehensive new unit tests in `MetaPrior_FourPillars/tests/test_ems_g0.py`:
   - **Bit-for-bit C99 vs Python `_reference` parity stress test** across:
     - `mutual_aid=True` and `mutual_aid=False`,
     - overloaded shifts with 1-unit bottleneck zones (`stock = [1, 1, ..., U-23]`), high reserves (`reserve == stock`), diversions, relocations, shift-change rebasing with in-flight legs, and long-drain retries (`blocks` extension) — asserting **`np.testing.assert_array_equal` (`0.0` exact diff!)** on `wait`, `scalar_losses`, `weighted_ru_data`, and EVERY array in `aux_metrics` (including `fingerprint` / `HASH` and `retry_count`)!
   - **Staging cache correctness & tamper-rejection test**: verify cached reload matches uncached reload bit-for-bit and that modifying a `.csv.gz` still raises `ValueError`.
   - **Validation cache safety test**: verify `test_invalid_model_rejected_before_native_dispatch` passes and mutating any writable array still triggers rejection.
3. Run a **before-vs-after micro-benchmark** on `synthetic_mini()` (including extreme bottleneck `no_mutual_aid` shifts!) and report exact throughput (`shifts/s`) and speedup ratios in your final summary.
4. Keep `git diff` clean and strictly inside the 4 whitelisted files. Do NOT commit or push (Neon will inspect diff, benchmark on real NYC EMS data on the cluster, and commit).
