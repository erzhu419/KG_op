**NEEDS_FIX**

- **Observation variance mismatch.** Forward scoring adds only `noise_var + 1e-7` (`src/models/prequential_bank.py:72`), but analytic LOO includes a second diagonal jitter (`src/models/gp_core.py:55`), `1e-8` for Exact/SAAS/UK and `1e-9` for Hybrid. Exact/SAAS/UK also use a higher LOO variance floor, producing a 100× discrepancy in a small-scale test (`src/models/gp_core.py:342`, `src/models/gp_core.py:488`, `src/models/gp_core.py:732`).
- **Theorem B mixture is not exact.** Flooring posterior weights before scoring breaks normalization (`src/models/prequential_bank.py:832`). A two-step check reported −689.90 nats instead of −1000.00, while the inequality flag still passed.

Hybrid gradients, GLS/KKT, per-fold LOO against the stored covariance, and PSD checks passed. No leakage or dispatch blocker found.