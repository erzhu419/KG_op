Verified `4fc43152` → `01772f31` on `paper3/causal-blanket-fnbo`. Both items are closed, with **0 P0 / 0 P1**.

- **C2-P0-2** — `_verify_arm_receipt` requires both `gc_obs` and replayed `gc_sim` to be `<= 1e-12`, computes qualification metrics from `(f_sim, ge_sim, gc_sim)`, uses `Y_sim` for Student‑t₅ replay, and compares cached metrics with `rel_tol=0.0, abs_tol=1e-9`.
- **C2-P0-3** — `student_t_log_predictive_density` raises `ValueError` for `bool`, `NaN`, either infinity, and `df <= 0`.

All **7 focused deterministic cases passed**. The receipt test caught independent in-memory reversions of the replayed ceiling and metric inputs. The `Y_sim` input and absolute-only tolerance were confirmed by diff inspection. Only the three named Python files changed. The other four changes were workflow artifacts.

TIER1_VERDICT: PASS