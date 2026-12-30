# Exploratory Read-Only Archive Geometry Table (`confirm_v1.1b`)

- **Provenance & Read-Only Guarantee**: Computed strictly read-only from the untouched completed `confirm_v1.1b` cluster archive banks (`/home/zhengliang01/scheduleurm_work/ArchiveSubspaceIS_Cluster/runs/confirm_v11b_live`) via `attachments/ArchiveSubspaceIS_R5_geometry.py` (`python -B -`). Zero files written to the cluster, zero new simulations, zero target-result access, zero refitting, and zero changes to any frozen ledger or repository code.
- **Authenticated Digests Verified by Script**:
  - Completed live reservation receipt SHA-256: `5487ed5cc7c92892970412a2e4fc8fe97cbd6d6d60ef79b7a2a07e6e30f25c1d`
  - `prepared.json` SHA-256: `c045b801198ebe9d484f2795fd5cbad501bec5612c06098a4c24061968a3809f`
  - Executed `confirm_v1.1b` `code_sha`: `ba6e4ccf1d2d2663f28964502cab05622fc3417438b71a7938732644e49d9480`
  - `dry_run_dev`: `False`
  - Both `ieee300.npz` and `kf49_2018_2025.npz` streamed and matched exact SHA-256 hashes recorded in `prepared.json` (`U` orthonormality error `< 1e-9`).

## Verified Output (Exploratory Archive Geometry in Standardized Gaussian Input Coordinates)

| Domain | $d$ | $k$ | $m$ | Effective count | Effective / $d$ | $m/d$ | $C_m$ | $C_{\max}$ | Score share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ieee300` | 191 | 3 | 3 | 6.11 | 0.0320 | 0.0157 | 0.5081 | 0.6749 | 0.8299 |
| `ieee300` | 191 | 3 | 8 | 6.11 | 0.0320 | 0.0419 | 0.8287 | 0.8478 | 0.9412 |
| `kf49_2018_2025` | 49 | 3 | 3 | 22.12 | 0.4513 | 0.0612 | 0.1709 | 0.2293 | 0.4946 |
| `kf49_2018_2025` | 49 | 3 | 7 | 22.12 | 0.4513 | 0.1429 | 0.4616 | 0.4745 | 0.7312 |

### Definitions & Strict Interpretive Scope
- $k = 3$ is the frozen Wishart rotated rank; $m$ is the matched ($m = k$) or archive-selected tuned ($m = k_{\mathrm{axis}}$) coordinate rank (`m = 3, 8` on `ieee300`; `m = 3, 7` on `kf49_2018_2025`).
- $\ell_j = \|U_{j,:}\|_2^2$ is the coordinate leverage of the frozen rotated subspace $U \in \mathbb{R}^{d \times k}$; **Effective count** $= k^2 / \sum_{j=1}^d \ell_j^2$.
- $S_m$ is the frozen stable top-$m$ marginal coordinate set ranked by $s_j = \bar Z_j^2 + \tfrac{1}{2}(\widehat{\mathrm{Var}}_0(Z_j) - 1)^2$ on the archived tail rows (`n_tail = 2,460` on `ieee300`, `621` on `kf49_2018_2025`).
- $C_m = \sum_{j \in S_m} \ell_j / k$ is the fraction of rank-$k$ rotated leverage captured by $S_m$; $C_{\max}$ is the maximum possible leverage share on any $m$ coordinates; $m/d$ is the uniform-subset reference; **Score share** $= \sum_{j \in S_m} s_j / \sum_{j=1}^d s_j$.
- **Strict Caveats**:
  1. These coordinates are standardized Gaussian latent innovations mapped through domain Cholesky factors (`confirmation_domains.py`), NOT raw physical buses or uncoupled industry returns. Concentration (`6.11 / 191 = 3.20%` vs `22.12 / 49 = 45.13%`) describes latent-coordinate geometry of the frozen archive representation and does **not** independently establish causal physical single-bus bottlenecks or causal Wishart rank under-selection.
  2. The stark contrast between concentrated leverage on `ieee300` (`C_8 = 0.8287`, score share `0.9412`, effective count `3.20%` of $d$) and delocalized leverage on `kf49_2018_2025` (`C_3 = 0.1709`, ceiling `0.2293`, effective count `45.13%` of $d$) provides a purely descriptive geometric correlate for why rotation decisively beat matched coordinate selection on `kf49_2018_2025` (`6.98×`) while tuned coordinate selection (`m = 8`) outperformed rotated rank-3 on `ieee300` (`22.20×` vs `7.22×`).
