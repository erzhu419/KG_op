Implemented the optimizations in all four whitelisted files. **Both performance targets were exceeded on the 300-unit bottleneck benchmark, with zero observed numerical drift.**

### Performance results

Single-core benchmarks against the original kernel at `012a0cee`, using `synthetic_mini()` and scaled synthetic stress cases. Results are medians of seven runs, in shifts per second.

| Workload | Mutual aid | `_day` before → after | Speedup | `eval_batch` before → after | Speedup |
|---|---|---:|---:|---:|---:|
| Standard mini | Yes | 57,444.29 → 178,800.30 | 3.11× | 38,657.97 → 75,341.00 | 1.95× |
| Standard mini | No | 143,425.54 → 245,504.39 | 1.71× | 64,877.01 → 85,672.89 | 1.32× |
| 300 units, 2,400 calls | Yes | 554.67 → 4,727.03 | **8.52×** | 563.27 → 4,447.04 | **7.90×** |
| 300 units, 2,400 calls | No | 1,229.93 → 4,987.37 | 4.05× | 1,167.19 → 4,485.99 | 3.84× |
| Extreme bottleneck | Yes | 1,519.97 → 12,478.19 | **8.21×** | 1,449.74 → 8,178.28 | **5.64×** |
| Extreme bottleneck | No | 48.19 → 10,006.55 | **207.67×** | 48.22 → 3,009.11 | **62.40×** |

The extreme bottleneck contained 240 calls, reached 231 queued incidents, and required 187.5 simulated hours to drain.

| Additional optimization | Before | After |
|---|---:|---:|
| Validation of 5M float64 elements | 4.003 ms | 0.015 ms |
| Generated 24-month staging fixture | 305.64 ms | 5.46 ms |

Real NYC cluster throughput remains unverified.

### Equivalence and verification

- **72,000 randomized shifts** matched the original C kernel byte-for-byte, including all waits, 15 metrics and 2,960 horizon retries.
- **7,212 shifts** independently matched Python `_reference` with zero numerical difference.
- AddressSanitizer and UndefinedBehaviorSanitizer passed 12,000 sparse-fleet shifts.
- **139/139 relevant tests passed** directly in the checkout, including seven new tests.
- **628/628 full-suite tests passed** in a temporary test tree using three SHA-256-verified development fixtures missing from this checkout. The initial checkout-wide run had 12 MMLIB fixture-related failures and errors.

The implementation preserves the 20-block initial horizon, exact FIFO dispatch ordering, reserve timeouts, custody guards, manifest verification, deadline checks and ABI bounds. I also added shared pre-shift computation for fixed-budget batches and conservative nearest-zone pruning that preserves rounded ETA ties.

`git diff --check` passes. My edits are confined to the four approved files. Existing `workflow/` changes remain untouched. Nothing was committed or pushed.